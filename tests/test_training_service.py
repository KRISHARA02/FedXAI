"""Unit tests for Phase 5 TrainingService."""

import os
import time
import unittest
from backend.app.schemas.training import TrainingStartRequest
from backend.app.services.training_service import TrainingService


class TestTrainingService(unittest.TestCase):
    """Test suite for TrainingService."""

    def setUp(self):
        self.service = TrainingService()

    def test_configuration_validation(self):
        """Test configuration validation for invalid parameters."""
        # Invalid model
        with self.assertRaises(ValueError):
            self.service.validate_request(TrainingStartRequest(model="invalid_model"))

        # Invalid epochs
        with self.assertRaises(ValueError):
            self.service.validate_request(TrainingStartRequest(epochs=0))

        # Invalid batch size
        with self.assertRaises(ValueError):
            self.service.validate_request(TrainingStartRequest(batch_size=0))

        # Invalid learning rate
        with self.assertRaises(ValueError):
            self.service.validate_request(TrainingStartRequest(learning_rate=-0.01))

    def test_start_training_job_execution_and_artifacts(self):
        """Test launching a 2-epoch background training job and verifying experiment directory artifacts."""
        req = TrainingStartRequest(
            model="multimodal",
            epochs=2,
            batch_size=8,
            learning_rate=0.001,
            seed=42,
        )

        job_id = self.service.start_training_job(req)
        self.assertIsNotNone(job_id)
        self.assertTrue(job_id.startswith("job_exp_"))

        # Poll until completed
        max_wait = 20
        start_time = time.time()
        completed = False

        while time.time() - start_time < max_wait:
            status_res = self.service.get_job_status(job_id)
            if status_res and status_res.status in ("completed", "failed", "cancelled"):
                completed = True
                break
            time.sleep(0.5)

        self.assertTrue(completed)
        final_status = self.service.get_job_status(job_id)
        self.assertEqual(final_status.status, "completed")
        self.assertEqual(final_status.current_epoch, 2)
        self.assertIsNotNone(final_status.latest_metrics)
        self.assertIsNotNone(final_status.best_metrics)

        # Check experiment directory structure
        exp_dir = final_status.experiment_dir
        self.assertTrue(os.path.exists(exp_dir))
        self.assertTrue(os.path.exists(os.path.join(exp_dir, "config.yaml")))
        self.assertTrue(os.path.exists(os.path.join(exp_dir, "metrics.json")))
        self.assertTrue(os.path.exists(os.path.join(exp_dir, "summary.json")))
        self.assertTrue(os.path.exists(os.path.join(exp_dir, "checkpoints", "best.pt")))
        self.assertTrue(os.path.exists(os.path.join(exp_dir, "checkpoints", "latest.pt")))

    def test_job_cancellation(self):
        """Test cancelling a queued/running training job."""
        req = TrainingStartRequest(
            model="multimodal",
            epochs=10,
            batch_size=8,
            learning_rate=0.001,
            seed=42,
        )
        job_id = self.service.start_training_job(req)
        time.sleep(0.2)
        success = self.service.cancel_job(job_id)
        self.assertTrue(success)

        # Wait for thread to notice cancellation
        time.sleep(1.0)
        status_res = self.service.get_job_status(job_id)
        self.assertIn(status_res.status, ("cancelled", "completed"))


if __name__ == "__main__":
    unittest.main()

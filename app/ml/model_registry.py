"""Model registry (FR-03, FR-25): versioned, checksummed and signed model artefacts.

An artefact is one JSON file holding everything a node needs for inference:
weights, the frozen preprocessing parameters, the probability calibration, the
decision threshold and the SHAP reference input. It holds no patient record - the reference input is the
consortium average: standardised values of 0 and, for each missing-value flag, the share of
records missing that feature.

Integrity: the registry index stores each file's SHA-256 and an HMAC-SHA256 of
that hash with the consortium signing key (FEDXAI_SIGNING_KEY). Loading a file
whose hash or signature does not match fails. This is a shared-key signature,
not a public-key one.

Lifecycle per task: candidate -> released (passed the release gate) or
rejected; a site administrator explicitly activates a released version and can
roll back by activating any earlier released version.
"""

import hashlib
import hmac
import json
import os
import threading
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import torch

from ml.data.preprocessing import FeaturePreprocessor
from ml.evaluation import calibration as calib
from ml.models.tabular_mlp import TabularMLP

TASKS = {
    "progression": {"classes": ["sMCI", "pMCI"], "title": "Risk of progressing from mild cognitive impairment to dementia within 24 months"},
    "staging": {"classes": ["CN", "MCI", "AD"], "title": "Current stage (normal cognition, mild cognitive impairment or Alzheimer's dementia)"},
}

DEV_SIGNING_KEY = "fedxai-development-key-change-me"


def next_version(latest: Optional[dict], major_release: bool) -> tuple:
    """(major, minor) of the version after `latest`. Entries from before major.minor numbering count as n.0."""
    if latest is None:
        return 1, 0
    major, minor = latest.get("major", latest["version"]), latest.get("minor", 0)
    return (major + 1, 0) if major_release else (major, minor + 1)


class RegistryError(Exception):
    pass


class IntegrityError(RegistryError):
    """The artefact file does not match its recorded hash or signature."""


class LoadedModel:
    """An artefact loaded for inference on a node."""

    def __init__(self, entry: dict, artefact: dict) -> None:
        self.entry = entry
        self.version_id = entry["version_id"]
        self.task = artefact["task"]
        self.class_names = artefact["class_names"]
        self.threshold = float(artefact["decision_threshold"])
        # Artefacts written before calibration existed have none: their probabilities are the raw softmax.
        self.calibration = artefact.get("calibration")
        self.reference = np.asarray(artefact["reference_input"], dtype=np.float32)
        self.preprocessor = FeaturePreprocessor.from_dict(artefact["preprocessor"])
        spec = artefact["model"]
        self.model = TabularMLP(spec["in_features"], spec["num_classes"], spec["hidden"])
        self.model.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in artefact["state_dict"].items()})
        self.model.eval()

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        """Calibrated class probabilities, one row per input."""
        with torch.no_grad():
            logits = self.model(torch.from_numpy(np.asarray(inputs, dtype=np.float32))).numpy()
        return calib.apply(logits, self.calibration)


class ModelRegistry:
    def __init__(self, root: str = os.path.join("data", "registry"), signing_key: Optional[str] = None) -> None:
        self.root = root
        key = signing_key or os.getenv("FEDXAI_SIGNING_KEY")
        if not key and os.getenv("ENVIRONMENT", "development") != "development":
            raise RegistryError("FEDXAI_SIGNING_KEY must be set outside development (security register SEC-06)")
        self.key = (key or DEV_SIGNING_KEY).encode()
        self._lock = threading.Lock()
        os.makedirs(root, exist_ok=True)

    # --- index -------------------------------------------------------------------------
    @property
    def _index_path(self) -> str:
        return os.path.join(self.root, "index.json")

    def _read_index(self) -> List[dict]:
        if not os.path.exists(self._index_path):
            return []
        with open(self._index_path, encoding="utf-8") as f:
            return json.load(f)

    def _write_index(self, entries: List[dict]) -> None:
        tmp = self._index_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2)
        os.replace(tmp, self._index_path)

    def list_versions(self, task: Optional[str] = None) -> List[dict]:
        entries = self._read_index()
        return [e for e in entries if task is None or e["task"] == task]

    def get(self, version_id: str) -> dict:
        for entry in self._read_index():
            if entry["version_id"] == version_id:
                return entry
        raise RegistryError(f"Unknown model version '{version_id}'")

    def active(self, task: str) -> Optional[dict]:
        return next((e for e in self._read_index() if e["task"] == task and e["active"]), None)

    # --- writing -----------------------------------------------------------------------
    def _sign(self, digest: str) -> str:
        return hmac.new(self.key, digest.encode(), hashlib.sha256).hexdigest()

    def register(
        self,
        task: str,
        model: TabularMLP,
        preprocessor: FeaturePreprocessor,
        decision_threshold: float,
        metrics: dict,
        training: dict,
        gate: dict,
        calibration: Optional[dict] = None,
        major_release: bool = False,
    ) -> dict:
        """Write a new artefact and add it to the index as released or rejected, per the gate.

        Versions are numbered major.minor: the first model of a task is 1.0, every later one raises the
        minor number (each monthly cycle: 1.1, 1.2, ...), and `major_release` (the December cycle) starts
        the next major version at .0. `version` stays a plain counter in creation order, for sorting.
        """
        with self._lock:
            entries = self._read_index()
            previous = [e for e in entries if e["task"] == task]
            number = 1 + max((e["version"] for e in previous), default=0)
            major, minor = next_version(max(previous, key=lambda e: e["version"], default=None), major_release)
            version_id = f"{task}-v{major}.{minor}"
            artefact = {
                "format": "fedxai-artefact/1",
                "task": task,
                "version_id": version_id,
                "class_names": TASKS[task]["classes"],
                "model": {"in_features": model.in_features, "num_classes": model.num_classes, "hidden": model.hidden},
                "state_dict": {k: v.detach().cpu().numpy().tolist() for k, v in model.state_dict().items()},
                "preprocessor": preprocessor.to_dict(),
                "decision_threshold": decision_threshold,
                "calibration": calibration,
                "reference_input": preprocessor.reference_input().tolist(),
            }
            path = os.path.join(self.root, f"{version_id}.json")
            payload = json.dumps(artefact, sort_keys=True).encode()
            with open(path, "wb") as f:
                f.write(payload)
            digest = hashlib.sha256(payload).hexdigest()
            entry = {
                "version_id": version_id,
                "task": task,
                "version": number,
                "major": major,
                "minor": minor,
                "file": os.path.basename(path),
                "sha256": digest,
                "signature": self._sign(digest),
                "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "status": "released" if gate.get("passed") else "rejected",
                "gate": gate,
                "metrics": metrics,
                "training": training,
                "active": False,
                "activated_at": None,
                "activated_by": None,
            }
            entries.append(entry)
            self._write_index(entries)
            return entry

    def activate(self, version_id: str, user: str) -> dict:
        """Make a released version the one this node uses. Also used for roll back."""
        with self._lock:
            entries = self._read_index()
            target = next((e for e in entries if e["version_id"] == version_id), None)
            if target is None:
                raise RegistryError(f"Unknown model version '{version_id}'")
            if target["status"] != "released":
                raise RegistryError(f"{version_id} did not pass the release gate and cannot be activated")
            self.verify(target)
            for entry in entries:
                if entry["task"] == target["task"]:
                    entry["active"] = entry["version_id"] == version_id
            target["activated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            target["activated_by"] = user
            self._write_index(entries)
            return target

    # --- reading -----------------------------------------------------------------------
    def verify(self, entry: dict) -> bytes:
        path = os.path.join(self.root, entry["file"])
        if not os.path.exists(path):
            raise IntegrityError(f"Artefact file for {entry['version_id']} is missing")
        with open(path, "rb") as f:
            payload = f.read()
        digest = hashlib.sha256(payload).hexdigest()
        if digest != entry["sha256"]:
            raise IntegrityError(f"{entry['version_id']}: file hash does not match the registry")
        if not hmac.compare_digest(self._sign(digest), entry["signature"]):
            raise IntegrityError(f"{entry['version_id']}: signature check failed")
        return payload

    def load(self, version_id: str) -> LoadedModel:
        entry = self.get(version_id)
        return LoadedModel(entry, json.loads(self.verify(entry)))

    def load_active(self, task: str) -> Optional[LoadedModel]:
        entry = self.active(task)
        return self.load(entry["version_id"]) if entry else None

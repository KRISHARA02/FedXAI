"""Model registry (FR-03, FR-25): versioned, checksummed and signed model artefacts.

An artefact is one JSON file holding everything a node needs for inference:
weights, the frozen preprocessing parameters, the probability calibration, the
decision threshold and the SHAP reference input. It holds no patient record - the reference input is the
consortium average: standardised values of 0 and, for each missing-value flag, the share of
records missing that feature.

Integrity: the registry index stores each file's SHA-256 and an Ed25519 signature of that hash
made with the federation's private key (app/ml/signing.py); hospitals verify it with the public
key. Versions registered before public-key signing carry an HMAC-SHA256 with the shared key
(FEDXAI_SIGNING_KEY) and are still verified that way. Loading a file whose hash or signature
does not match fails.

Lifecycle per task: candidate -> released (passed the release gate) or rejected; a released
version becomes active when the federation activates it (super administrator's request, or the
monthly scheduler). If the active version fails, `rollback` withdraws it and reactivates the
version it replaced; any earlier released version can also be activated directly.
Revocation is different: a revoked version is no longer trusted anywhere and can never be
activated, restored or loaded again. Revocations are signed by the federation and kept in
revocations.json, which every hospital can verify with the public key.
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
from ml.models.unified_net import UnifiedNet
from ml.signing import FederationKeys, SigningError

TASKS = {
    "progression": {"classes": ["sMCI", "pMCI"], "title": "Risk of progressing from mild cognitive impairment to dementia within 24 months"},
    "staging": {"classes": ["CN", "MCI", "AD"], "title": "Current stage (normal cognition, mild cognitive impairment or Alzheimer's dementia)"},
    # One network for both questions (ml/models/unified_net.py): stage probabilities + 12/24-month dementia risk.
    "unified": {"classes": ["CN", "MCI", "AD"], "horizons": [12, 24],
                "title": "Current stage and risk of Alzheimer's dementia within 12 and 24 months"},
}

DEV_SIGNING_KEY = "fedxai-development-key-change-me"


def next_version(latest: Optional[dict], major_release: bool) -> tuple:
    """(major, minor) of the version after `latest`. Entries from before major.minor numbering count as n.0."""
    if latest is None:
        return 1, 0
    major, minor = latest.get("major", latest["version"]), latest.get("minor", 0)
    return (major + 1, 0) if major_release else (major, minor + 1)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RegistryError(Exception):
    pass


class IntegrityError(RegistryError):
    """The artefact file does not match its recorded hash or signature."""


class RevokedError(RegistryError):
    """The version was revoked by the federation and must not be used."""


class KeyUnavailableError(IntegrityError):
    """The artefact cannot be checked on this node: the federation public key is missing, or is not the
    key the version was signed with. A configuration problem, not a faulty model, so it must not trigger
    an automatic rollback."""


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
        net = UnifiedNet if spec.get("arch") == UnifiedNet.arch else TabularMLP
        self.model = net(spec["in_features"], spec["num_classes"], spec["hidden"])
        self.model.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in artefact["state_dict"].items()})
        self.model.eval()

    def predict(self, inputs: np.ndarray) -> np.ndarray:
        """Calibrated class probabilities, one row per input."""
        with torch.no_grad():
            logits = self.model(torch.from_numpy(np.asarray(inputs, dtype=np.float32))).numpy()
        return calib.apply(logits, self.calibration)

    def predict_risk(self, inputs: np.ndarray) -> np.ndarray:
        """Unified network only: calibrated risk of dementia within (12, 24) months, one row per input."""
        with torch.no_grad():
            logits = self.model(torch.from_numpy(np.asarray(inputs, dtype=np.float32))).numpy()
        return calib.apply_risk(logits, self.calibration)


class ModelRegistry:
    def __init__(self, root: str = os.path.join("data", "registry"), signing_key: Optional[str] = None,
                 keys: Optional[FederationKeys] = None) -> None:
        self.root = root
        # A new development key pair is made only while nothing in this registry is signed with one.
        self.keys = keys or FederationKeys(os.path.join(os.path.dirname(os.path.abspath(root)), "federation", "keys"),
                                           create=not self._holds_public_key_signatures())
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

    def _holds_public_key_signatures(self) -> bool:
        if os.path.exists(os.path.join(self.root, "revocations.json")):
            return True
        return any(e.get("signature_ed25519") for e in self._read_index())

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

    # --- revocation ---------------------------------------------------------------------------
    @property
    def _revocations_path(self) -> str:
        return os.path.join(self.root, "revocations.json")

    @staticmethod
    def _revocation_bytes(record: dict) -> bytes:
        fields = {k: record[k] for k in ("version_id", "sha256", "revoked_at", "reason", "issued_by")}
        return json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()

    def revocations(self) -> List[dict]:
        """The signed revocation list; each record says whether its signature verifies."""
        if not os.path.exists(self._revocations_path):
            return []
        with open(self._revocations_path, encoding="utf-8") as f:
            records = json.load(f)
        return [{**r, "signature_valid": self._verify_revocation(r)} for r in records]

    def _verify_revocation(self, record: dict) -> bool:
        try:
            return self.keys.verify(self._revocation_bytes(record), record.get("signature"))
        except SigningError:  # no public key here; is_revoked still honours the registry's own record
            return False

    def revoked_ids(self, entries: Optional[List[dict]] = None) -> set:
        """Versions that must never be used: a revocation signed by the federation, or one the registry
        itself recorded (kept even if the key that signed it is later lost or replaced). An entry added
        to revocations.json without a valid signature is ignored."""
        signed = {r["version_id"] for r in self.revocations() if r["signature_valid"]}
        recorded = {e["version_id"] for e in (entries if entries is not None else self._read_index()) if e.get("revoked")}
        return signed | recorded

    def is_revoked(self, version_id: str) -> bool:
        return version_id in self.revoked_ids()

    def revoke(self, version_id: str, user: str, reason: str) -> dict:
        """Revoke a version everywhere. The caller restores another version first if this one is active."""
        with self._lock:
            entries = self._read_index()
            target = next((e for e in entries if e["version_id"] == version_id), None)
            if target is None:
                raise RegistryError(f"Unknown model version '{version_id}'")
            if self.is_revoked(version_id):
                raise RegistryError(f"{version_id} is already revoked")
            record = {"version_id": version_id, "sha256": target["sha256"], "revoked_at": _now(),
                      "reason": reason, "issued_by": user, "key_id": self.keys.key_id}
            record["signature"] = self.keys.sign(self._revocation_bytes(record))
            records = [{k: v for k, v in r.items() if k != "signature_valid"} for r in self.revocations()] + [record]
            tmp = self._revocations_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(records, f, indent=2)
            os.replace(tmp, self._revocations_path)
            target.update(active=False, revoked=True, revoked_at=record["revoked_at"], revoked_by=user, revoked_reason=reason)
            self._write_index(entries)
            return target

    def signature_status(self, entry: dict) -> str:
        """verified (public key), verified_shared_key (older HMAC), invalid, or missing_file. Never raises."""
        try:
            self.verify(entry)
        except KeyUnavailableError:
            return "key_unavailable"
        except IntegrityError as exc:
            return "missing_file" if "missing" in str(exc) else "invalid"
        return "verified" if entry.get("signature_ed25519") else "verified_shared_key"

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
                "model": {"in_features": model.in_features, "num_classes": model.num_classes, "hidden": model.hidden,
                          **({"arch": model.arch} if getattr(model, "arch", None) else {})},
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
                "signature_ed25519": self.keys.sign(digest.encode()),
                "key_id": self.keys.key_id,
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
            if self.is_revoked(version_id):
                raise RevokedError(f"{version_id} was revoked and is unavailable for activation")
            self.verify(target)
            current = next((e for e in entries if e["task"] == target["task"] and e["active"]), None)
            if current is not None and current is not target:
                target["replaced"] = current["version_id"]
            for entry in entries:
                if entry["task"] == target["task"]:
                    entry["active"] = entry["version_id"] == version_id
            target["activated_at"] = _now()
            target["activated_by"] = user
            target["withdrawn"] = False  # an administrator may deliberately restore a withdrawn version
            self._write_index(entries)
            return target

    def health_check(self, version_id: str) -> None:
        """Raise RegistryError unless the version loads, passes its integrity check and scores its reference input."""
        self._health_check(self.get(version_id))

    def _health_check(self, entry: dict) -> None:
        if self.is_revoked(entry["version_id"]):
            raise RevokedError(f"{entry['version_id']} was revoked by the federation")
        model = LoadedModel(entry, json.loads(self.verify(entry)))
        probs = model.predict(model.reference[None, :])
        if probs.shape != (1, len(model.class_names)) or not np.all(np.isfinite(probs)) or abs(float(probs.sum()) - 1) > 1e-3:
            raise RegistryError(f"{entry['version_id']} returned invalid probabilities for its reference input")

    def rollback(self, task: str, user: str, reason: str) -> Optional[dict]:
        """Withdraw the active version and reactivate the one it replaced.

        If that version is missing, withdrawn or fails its health check, the newest earlier released version
        that passes is used instead. Returns the reactivated entry, or None when no earlier version passes:
        the failed version is withdrawn anyway and the task has no active model until a new one is activated.
        """
        with self._lock:
            entries = self._read_index()
            current = next((e for e in entries if e["task"] == task and e["active"]), None)
            if current is None:
                raise RegistryError(f"No active {task} model to roll back")
            revoked = self.revoked_ids(entries)
            earlier = sorted((e for e in entries if e["task"] == task and e["status"] == "released"
                              and not e.get("withdrawn") and e["version_id"] not in revoked
                              and e["version"] < current["version"]),
                             key=lambda e: e["version"], reverse=True)
            earlier.sort(key=lambda e: e["version_id"] != current.get("replaced"))  # the replaced version first
            target = None
            for candidate in earlier:
                try:
                    self._health_check(candidate)
                except RegistryError:
                    continue
                target = candidate
                break
            now = _now()
            current.update(active=False, withdrawn=True, withdrawn_at=now, withdrawn_by=user, withdrawn_reason=reason)
            if target is not None:
                target.update(active=True, activated_at=now, activated_by=user, restored_from=current["version_id"])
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
        if entry.get("signature_ed25519"):
            try:
                key_id = self.keys.key_id
            except SigningError as exc:
                raise KeyUnavailableError(f"{entry['version_id']}: cannot be verified on this node: {exc}")
            if entry.get("key_id") and entry["key_id"] != key_id:
                raise KeyUnavailableError(f"{entry['version_id']}: signed with federation key {entry['key_id']}, "
                                          f"but this node has key {key_id}; restore the federation key files")
            if not self.keys.verify(digest.encode(), entry["signature_ed25519"]):
                raise IntegrityError(f"{entry['version_id']}: federation signature check failed")
        elif not entry.get("signature") or not hmac.compare_digest(self._sign(digest), entry["signature"]):
            raise IntegrityError(f"{entry['version_id']}: signature check failed")
        return payload

    def load(self, version_id: str) -> LoadedModel:
        entry = self.get(version_id)
        if self.is_revoked(version_id):
            raise RevokedError(f"{version_id} was revoked by the federation")
        return LoadedModel(entry, json.loads(self.verify(entry)))

    def load_active(self, task: str) -> Optional[LoadedModel]:
        entry = self.active(task)
        return self.load(entry["version_id"]) if entry else None

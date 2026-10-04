# FedXAI: Delivery Phases and Status

Phases follow PRD v2.2, section 10. Status as of 27 September 2026. Every measured value
comes from the synthetic cohort.

| Phase | Deliverable (PRD) | Status | Where |
|---|---|---|---|
| 0 | Data access application; Compose skeleton with one server and three nodes | Not started in code: cohort access pending; nodes run in one process | - |
| 1 | Schema for the 4.3 parameters; synthetic cohort with missingness; audit log | Done | `app/ml/data/cohort.py`, `app/backend/core/audit.py` |
| 2 | Centralised baseline with SHAP | Done in federated form (a one-site run is the centralised case) | `app/ml/federated/federation.py`, `app/ml/explainability/shapley.py` |
| 3 | ICV adjustment and harmonisation frozen into the model | Done (location/scale ComBat, no empirical Bayes) | `app/ml/data/preprocessing.py` |
| 4 | sMCI vs pMCI, imbalance-aware evaluation | Pipeline done; real-data gate needs ADNI (synthetic PR-AUC about 0.70) | `app/ml/evaluation/clinical_metrics.py` |
| 5 | Federation with SCAFFOLD, model registry, partition by site | Done in-process; Flower transport not built | `app/ml/federated/federation.py`, `app/ml/model_registry.py` |
| 6 | Privacy proof: egress allow-list, canary test | Allow-list and canary test done; packet capture needs separate processes | `app/ml/federated/egress.py`, `tests/test_egress_guard.py` |
| 7 | Clinician interface: auth, two-pane screen, feedback, report | Done (local accounts, no MFA) | `app/frontend/src/pages/PatientWorkspace.tsx` |
| 8 | Patient application | Not started | - |
| 9 | DP-SGD, epsilon sweep, membership inference | DP-SGD and accountant done; sweep and membership inference not done | `SiteNode._gradients`, `dp_sgd_epsilon` |
| 10 | Governance dashboard | Partial: per-run fairness and privacy report | `app/frontend/src/components/RunReport.tsx` |
| 11 | Health assistant | Not started | - |
| 12 | Hospital loop pilot: scheduled rounds, release gate, activation, rollback | Gate, activation and rollback done; scheduling and a real site not done | `release_gate`, `ModelRegistry.activate` |

## Earlier research track

Before PRD v2.0 narrowed the scope to structured measurements, the project built a 3D-MRI
pipeline: MRI CNN encoder, clinical MLP, fusion model, 3D Grad-CAM, a FedAvg coordinator with
gRPC transport, update-level DP noise, and scripts for real ADNI NIfTI data. That code and its
tests are kept unchanged under `ml/` and `scripts/` and behind the legacy API endpoints. Raw
image modelling is out of scope for version 1 (PRD 7.3), so it is not part of the clinical
workflow.

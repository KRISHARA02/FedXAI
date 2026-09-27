# FedXAI: Gap Analysis Against PRD v2.2

This analysis compares the code on branch `main` (commit `32eb2b2`) with the
product requirements document **FEDXAI-PRD-v2.2** (22 Sep 2026). It was written
before any changes were made. The "Change made" column in the final README/report
records what was actually done.

## 1. What the existing project is

| Area | What exists today |
|---|---|
| ML models | 3D CNN MRI encoder, 7-feature clinical MLP (with BatchNorm), MRI + clinical fusion model (`ml/models`) |
| Data | `MockADNIDataset` (random-noise 32³ "MRI" volumes and 7 clinical features); `RealADNIDataset` CSV/NIfTI loader that **synthesises an MRI volume when a scan is missing** |
| Federated learning | In-process FedAvg coordinator, plus a gRPC server/client transport (`ml/federated`) |
| Privacy | Update-level clipping + Gaussian noise; the epsilon formula is ad-hoc but labelled "Rényi DP accountant" |
| Explainability | 3D Grad-CAM, and a "SHAP" explainer that is really single-feature occlusion against a zero baseline |
| Backend | FastAPI: health, status (hard-coded phase list), models (hard-coded descriptions), datasets, centralised training jobs, federated jobs, explainability/diagnosis, auth |
| Auth | Email OTP with a **hard-coded bypass code `742918`**; "Google OAuth" that trusts the email sent by the browser; role derived from whether the token string contains "admin" |
| Frontend | 9 pages; dashboard shows hard-coded numbers ("94.2% macro-avg", "gRPC TLS Connected (Mayo, JHU, CC)", "HIPAA Safe-Harbor Verified"); demo users named after real hospitals; login falls back to a fake session when the backend is down |
| Tests | 71 passing tests (pytest) |

## 2. Main conflicts with the PRD

1. **Input modality.** PRD §4.3 and §7.3: version 1 uses *structured* measurements
   only (demographics, cognitive scores, APOE, CSF/plasma biomarkers, MRI-derived
   *volumes*). Raw MRI image modelling is explicitly out of scope. The existing
   product is built around a 3D MRI CNN and Grad-CAM.
2. **Prediction task.** PRD §4.2 / FR-05: the primary task is sMCI vs pMCI
   (conversion within 24 months); CN/MCI/AD staging is only a pipeline check.
   The existing code only does CN/MCI/AD.
3. **Aggregation.** FR-01: SCAFFOLD, with FedAvg/FedProx kept as baselines. The
   existing code has FedAvg only.
4. **Metrics.** PRD §8: accuracy/ROC-AUC are not acceptable headline metrics;
   PR-AUC and recall at specificity ≥ 0.70 are. Existing code reports accuracy/F1.
5. **Clinician workflow.** FR-11..13, FR-21: two-pane assessment screen,
   agree/uncertain/disagree feedback, report export, repeat visits. Not present.
6. **Model governance.** FR-03, FR-25: versioned, checksummed, signed model
   artefacts, a release gate, explicit activation and rollback. Checkpoints are
   just `.pt` files in `experiments/`.
7. **Privacy controls.** FR-17 egress allow-list, FR-18 DP-SGD with a reported
   budget, FR-19 tamper-evident audit log. Only update-level noise exists.
8. **Honesty of the UI.** Several numbers and badges are not produced by the
   system. These have to go.

**Resolution chosen:** keep the existing ML research modules (MRI encoder, fusion,
Grad-CAM, gRPC transport) and their tests untouched as a *research track*, but
build the product workflow (API + UI) around a structured-feature pipeline that
follows the PRD. This is the simplest way to satisfy the PRD without deleting
completed work.

## 3. Requirement-by-requirement status (before changes)

| ID | Requirement (short) | Existing implementation | Status | Planned change |
|---|---|---|---|---|
| FR-01 | ≥3 sites, SCAFFOLD, FedAvg/FedProx/FedNova baselines | FedAvg only, 3–5 simulated clients | Partial | Add SCAFFOLD and FedProx; keep FedAvg. FedNova not planned |
| FR-02 | Node trains locally, sends only weights/count/metrics | In-process clients return full state dicts | Partial | Clients return deltas, sample count, aggregate metrics only |
| FR-03 | Versioned, checksummed, signed models; activate/rollback | Checkpoint files only | Missing | Model registry: SHA-256 + HMAC signature, activate, roll back |
| FR-04 | Assessment runs on the node | Inference in the API process | Done (implicitly) | Keep; inference uses the locally activated artefact |
| FR-05 | pMCI probability + CN/MCI/AD staging | CN/MCI/AD only | Partial | Add progression task; keep staging |
| FR-06 | §4.3 parameters with units | 7 features, no units | Partial | 19 structured parameters with units and ranges |
| FR-07 | ICV adjustment + site harmonisation frozen into model | None | Missing | ICV adjustment + ComBat-style location/scale harmonisation from per-site sums, stored in the artefact |
| FR-08 | Partial inputs, missing flags, refuse over threshold | Median imputation, no flags | Partial | Missing-value indicators and a missingness threshold |
| FR-09 | Ranked signed SHAP + plain-language summary | Occlusion labelled "SHAP", no summary | Implemented differently | Shapley values (permutation sampling) on the probability scale + text summary |
| FR-10 | No explanation → no result | Not enforced | Missing | Assessment withheld if explanation fails |
| FR-11 | Two-pane clinician screen | Single-form diagnosis studio | Implemented differently | New assessment screen (explanation left, patient right) |
| FR-12 | Agree/uncertain/disagree | None | Missing | Feedback stored per assessment |
| FR-13 | Report export | None | Missing | HTML report download |
| FR-14 | Patient document upload + OCR + deletion | None | Missing | Not planned in this pass (patient app, phase 8) |
| FR-15 | Patient app never shows risk | No patient app | N/A | Not planned in this pass |
| FR-16 | Same input → same output at any node | Not tested | Partial | Deterministic inference + test |
| FR-17 | Egress allow-list | Shape/NaN validation on the server side | Partial | Allow-list guard on the client side before "transmission" + canary test |
| FR-18 | DP-SGD + reported budget | Update-level noise, ad-hoc epsilon | Implemented differently | Per-sample clipping DP-SGD + RDP accountant per site |
| FR-19 | Append-only tamper-evident audit | Text log with redaction | Partial | Hash-chained audit log with verification |
| FR-20 | Governance dashboard incl. fairness gap | None | Missing | Per-site metrics + recall gap by education/sex in run reports |
| FR-21 | Repeat assessments over time | None | Missing | Visits per patient, trend of key scores |
| FR-22 | Counterfactual queries (P2) | None | Missing | "Edit values and re-assess" only |
| FR-23 | Base model v0 on ADNI | Real-ADNI scripts exist (3D pipeline) | Partial | v0 = first federated run on the synthetic cohort; ADNI needs data access |
| FR-24 | Scheduled hospital loop | Manual jobs | Partial | Manual "start round set"; no scheduler |
| FR-25 | Release gate (per-site PR-AUC, ε) | None | Missing | Gate on per-site PR-AUC drop and ε ≤ 5 |
| FR-26..31 | Patient health assistant (LLM, SOS, medicines, Hindi) | None | Missing | Not planned in this pass |
| NFR-01 | Assessment + explanation < 5 s | Not measured | — | Measured in tests |
| NFR-05 | ε ≤ 5, δ = 1e-5 | Ad-hoc | — | Enforced by the release gate |
| NFR-09 | ≥ 70 % test coverage | Not measured | — | Tests for every new module |
| Stack | Flower, Opacus, Keycloak, PostgreSQL, Docker | gRPC, none, none, none, none | Implemented differently | Keep simple: in-process simulation, SQLite, local accounts. Documented as deviations |

## 4. Other problems found

* Auth bypass code `742918` accepted by the backend and the frontend.
* "Google OAuth" endpoint issues a token for any email the browser sends.
* Frontend creates a logged-in session when the backend is unreachable.
* Role resolution by substring (`"admin" in token`).
* Hard-coded dashboard metrics and compliance badges not backed by any check.
* Demo accounts named after real institutions (Mayo Clinic, Johns Hopkins).
* `RealADNIDataset` silently fabricates an MRI volume when a scan is missing, and
  the diagnosis endpoint fabricates one from the clinical scores.
* `scripts/prepare_adni_dataset.py` defaults to a Windows path of one developer.

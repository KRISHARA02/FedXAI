# FedXAI: Gap Analysis Against PRD v2.2

This analysis compares the code on branch `main` (commit `32eb2b2`) with the
product requirements document **FEDXAI-PRD-v2.2** (22 Sep 2026). Sections 1 to 4
were written before any change was made. Section 5 records the status after the
changes, with the code and tests that back each claim.

## 1. What the existing project is

| Area | What exists today |
|---|---|
| ML models | 3D CNN MRI encoder, 7-feature clinical MLP (with BatchNorm), MRI + clinical fusion model (`app/ml/models`) |
| Data | `MockADNIDataset` (random-noise 32³ "MRI" volumes and 7 clinical features); `RealADNIDataset` CSV/NIfTI loader that **synthesises an MRI volume when a scan is missing** |
| Federated learning | In-process FedAvg coordinator, plus a gRPC server/client transport (`app/ml/federated`) |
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

## 3. Requirement-by-requirement status (before the changes)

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
| FR-23 | Base model v0 on ADNI | Real-ADNI scripts exist (3D pipeline) | Partial | `scripts/build_adni_cohort.py` builds the three nodes from ADNIMERGE2 (2,957 participants, 73 sites); results in README section 7 |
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

## 5. Requirement mapping after the changes

Status: **Done** = implemented and tested; **Partial** = part of the requirement is
implemented; **Deviation** = the requirement is met a different way; **Missing** = not
implemented.

| ID | SRS requirement | Existing implementation (before) | Status now | Change made | Evidence |
|---|---|---|---|---|---|
| FR-01 | Rounds across 3+ sites, SCAFFOLD; FedAvg, FedProx, FedNova baselines | FedAvg, 3-5 clients | Partial | SCAFFOLD (option II control variates), FedProx and FedAvg in one module; FedAvg is the default because the three tie on ADNI in paired tests (README section 7); no Flower, no FedNova | `app/ml/federated/federation.py`; `test_scaffold_equals_fedavg_in_round_one`; `scripts/compare_aggregation.py` |
| FR-02 | Train locally, send only weights, count, metrics | Full state dicts returned | Done | Sites send `delta_w`, `delta_c`, `n`, loss, step count | `test_sites_only_send_deltas_counts_and_metrics` |
| FR-03 | Versioned, checksummed, signed; explicit activation; roll back | `.pt` checkpoints | Done | JSON artefacts, SHA-256 + HMAC-SHA256, activate / roll back; shared-key signature, not PKI | `app/ml/model_registry.py`; `test_activation_and_rollback`, `test_tampered_artefact_is_refused` |
| FR-04 | Assessment on the node | API inference | Done | Inference uses the locally stored, verified artefact; no call to the server | `clinical_service.run_assessment` |
| FR-05 | pMCI probability; CN/MCI/AD staging | CN/MCI/AD only | Done | Two tasks, each with its own versions; progression only for patients recorded as MCI | `TASKS` in `model_registry.py` |
| FR-06 | PRD 4.3 parameters with units | 7 features | Done | 20 parameters (19 model inputs + ICV) with units and accepted ranges; range validation on entry. Trail Making, GFAP, NfL and middle temporal/fusiform volumes are not included | `app/ml/data/cohort.py`; `test_out_of_range_values_are_rejected` |
| FR-07 | ICV adjustment + site harmonisation, frozen in artefact | None | Done | ICV adjustment; ComBat-style location/scale with age and sex kept, fitted from sums (no empirical-Bayes step) | `app/ml/data/preprocessing.py`; `test_harmonisation_removes_site_offset` |
| FR-08 | Partial inputs, flag missing, refuse beyond threshold | Median imputation | Done | Missing flags as model inputs; required fields; refusal above 50 % missing | `test_missing_data_rules`, `test_too_much_missing_data_is_refused` |
| FR-09 | Ranked signed SHAP + plain-language summary | Occlusion labelled SHAP | Done | Shapley values by sampled orderings on the calibrated probability scale, grouped per feature, against the consortium-average patient (missing rates included); template summary; global direction and stability check on ADNI | `app/ml/explainability/shapley.py`; `scripts/explain_global.py`; `test_shapley_matches_closed_form_for_linear_model`, `test_a_measurement_nobody_has_gets_no_credit` |
| FR-10 | No unexplained result | Not enforced | Done | Result withheld if SHAP fails or does not add up; nothing stored | `test_no_result_without_explanation` |
| FR-11 | Two-pane clinician screen | Single diagnosis form | Done | Explanation left, patient values right | `app/frontend/src/pages/PatientWorkspace.tsx` |
| FR-12 | Agree / uncertain / disagree | None | Done | Stored per assessment with note, user and time | `test_full_assessment_workflow` |
| FR-13 | Report: assessment, confidence, explanation, model version, advisory | None | Done | HTML report download; probabilities calibrated on validation patients (Platt / temperature scaling fitted from site sums), threshold chosen on validation patients | `clinical_service.render_report`; `app/ml/evaluation/calibration.py`; `tests/test_calibration.py` |
| FR-14 | Document upload, OCR, confirmation, deletion | None | Missing | Patient app not built | - |
| FR-15 | Patient app never shows risk | No patient app | Missing | Patient app not built; the clinician UI is the only interface | - |
| FR-16 | Identical input, identical output at any node | Not tested | Done | Deterministic preprocessing, eval-mode MLP, seeded SHAP | `test_same_input_same_answer_at_two_nodes` |
| FR-17 | Outbound allow-list, reject locally | Server-side shape check | Done | Guard runs site-side before a payload is "sent"; blocked payloads counted and audited | `app/ml/federated/egress.py`; `test_egress_guard.py` |
| FR-18 | DP-SGD, report the budget | Update noise, ad-hoc epsilon | Deviation | Own per-sample clipping (vectorised with `torch.func`) + RDP accountant instead of Opacus; epsilon per site in every run; settings tuned on validation patients within epsilon <= 5 | `SiteNode._gradients`, `dp_sgd_epsilon`, `scripts/tune_dp.py`; `test_epsilon_accountant_behaves`, `test_per_sample_gradients_match_one_backward_pass_per_patient` |
| FR-19 | Append-only, tamper-evident log of data access and federated events | Redacting text log | Done | Hash-chained `audit_log` table: sign-ins, patient views, visits, assessments, feedback, exports, training, activation | `app/backend/core/audit.py`; `test_audit_chain_detects_tampering` |
| FR-20 | Consortium dashboard: accuracy, privacy, explainability, fairness by age, sex, education | None | Partial | Each run reports per-site metrics, epsilon and recall by education band and sex; no age bands, no explainability score, no separate dashboard | `RunReport.tsx`, `Reports.tsx` |
| FR-21 | Repeat assessments, change over time | None | Done | Visits per patient; trend table of key scores and p(convert) | `PatientWorkspace.tsx` |
| FR-22 | Counterfactual query (P2) | None | Done | `what-if` endpoint re-runs edited values without saving | `test_what_if_does_not_store` |
| FR-23 | Base model v0 on ADNI across its sites | 3D ADNI scripts | Partial | ADNI baseline tables, whole ADNI sites grouped into three nodes (`app/ml/data/adni.py`); synthetic cohort stays the default | - |
| FR-24 | Scheduled retraining loop | Manual jobs | Partial | Runs started from the UI; no scheduler | `consortium_service.py` |
| FR-25 | Release gate: no site worse, epsilon within NFR-05, explicit activation | None | Done | Per-site comparison with the active version (tolerance 0.02) and epsilon <= 5; rejected versions cannot be activated | `release_gate`; `test_release_gate`, `test_rejected_version_cannot_be_activated` |
| FR-26 to FR-30 | Patient health assistant | None | Missing | Not started (PRD phase 11) | - |
| FR-31 | Ayurveda (version 2) | None | Missing | Version 2 | - |
| NFR-01 | Assessment + explanation < 5 s | - | Done | About 25 ms on a laptop CPU | `test_full_assessment_workflow` |
| NFR-02 | One round, three nodes < 10 min | - | Done | Under 1 s per round in-process | - |
| NFR-05 | Epsilon <= 5, delta = 1e-5 | - | Done | Enforced by the release gate; defaults give 2.2 to 4.2 | run reports |
| NFR-06, NFR-07 | Access revocation; AES-256 / TLS 1.3 | - | Missing | Sessions expire after 8 h and accounts can be deactivated in the DB; no encryption at rest or TLS | - |
| NFR-09 | >= 70 % test coverage | - | Partial | 57 new tests covering every new module; coverage not measured (no coverage tool in requirements) | `tests/` |
| NFR-10 | No GPU needed | - | Done | Runs on CPU | - |
| NFR-11 to NFR-14 | Assistant performance and safety | - | Missing | No assistant | - |

### Other issues found in section 4, and what happened

| Issue | Action |
|---|---|
| OTP bypass code `742918` in the backend | Removed |
| "Google OAuth" endpoint that trusts the browser's email | Removed |
| Frontend fake login when the backend is down; demo users named after real hospitals | Removed with the old login page |
| Hard-coded dashboard metrics and compliance badges | Removed with the old dashboard; the new overview shows only node data |
| Role by substring in token (legacy endpoints) | Unchanged; the clinical endpoints use database sessions with explicit roles |
| `RealADNIDataset` and `/api/explainability/diagnose` fabricate MRI volumes | Unchanged (research track); not reachable from the clinical interface |
| Windows path default in `prepare_adni_dataset.py` | Unchanged (research track) |

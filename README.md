# FedXAI

A privacy-preserving, federated and explainable clinical decision-support prototype for the
**early detection of Alzheimer's disease**. It estimates, for a patient with mild cognitive
impairment (MCI), the probability of progressing to Alzheimer's disease within 24 months, and
explains every estimate with SHAP.

Final-year project, Dept. of CSE (Data Science), AKGEC Ghaziabad. Requirements:
*FedXAI Product Requirements Document v2.2* (FEDXAI-PRD-v2.2). How the code maps to each
requirement is in [docs/SRS_GAP_ANALYSIS.md](docs/SRS_GAP_ANALYSIS.md).

> **Research prototype.** All patient and hospital data in this repository is synthetic. Real
> ADNI data can be built locally (section 14) and is never committed. No number the system
> produces is a clinical finding. It is not a medical device and must not be
> used for clinical decisions.

---

## 1. Overview

Each hospital runs a **node**: a FastAPI backend with its own SQLite database and a React
interface. Clinicians register patients, record visit measurements and run assessments on the
node. Site administrators start **federated training** runs in which every participating
hospital trains the shared model on its own patients and sends back only model updates. Each
resulting model version passes a **release gate** and is **activated explicitly** by the site.

For the prototype, one node plays Hospital A and also hosts the aggregation server; Hospitals B
and C are simulated in the same process with their own datasets: a synthetic cohort by default,
or real ADNI baseline records grouped by ADNI site (section 7).

## 2. Problem statement

Predicting which MCI patients will progress needs longitudinal data from many memory clinics,
because no single clinic sees enough progression. Privacy law (DPDP Act 2023) and hospital
governance forbid pooling those records. And an unexplained risk score is not something a
clinician can act on. FedXAI moves the learning instead of the data and attaches an explanation
to every result (PRD section 2).

## 3. Objectives

| PRD goal | What the prototype does |
|---|---|
| G1 detect risk earlier | Probability of MCI-to-AD progression within 24 months, computed on the node in ~25 ms |
| G2 portable and legible | Every result carries ranked SHAP contributions and a plain-language summary; exportable report; identical input gives identical output on any node with the same version |
| G3 accuracy to rely on | Federated training across three sites with site harmonisation, per-site evaluation and a release gate |

## 4. Functional requirements: status

Full table with evidence: [docs/SRS_GAP_ANALYSIS.md](docs/SRS_GAP_ANALYSIS.md#5-requirement-mapping-after-the-changes).

| Status | Requirements |
|---|---|
| Implemented | FR-02 local training, FR-03 versioning/signing/activation/rollback, FR-04 local inference, FR-05 progression + staging, FR-06 parameters with units, FR-07 ICV adjustment + harmonisation frozen in the model, FR-08 missing data, FR-09 SHAP + summary, FR-10 no result without explanation, FR-11 two-pane screen, FR-12 agree/uncertain/disagree, FR-13 report export, FR-16 same answer at every node, FR-17 egress allow-list, FR-18 DP-SGD with reported epsilon, FR-19 tamper-evident audit log, FR-21 visits over time, FR-22 what-if re-run, FR-25 release gate |
| Partial | FR-01 (SCAFFOLD, FedAvg, FedProx; no Flower, no FedNova), FR-20 (per-site metrics and fairness gap per run; no separate consortium dashboard), FR-23 (base model trained on ADNI baseline tables from 73 sites grouped into three nodes, not on separate hospital data), FR-24 (runs are started manually, not scheduled) |
| Not implemented | FR-14, FR-15 patient app and document OCR; FR-26 to FR-30 patient health assistant; FR-31 (version 2) |

## 5. System architecture

```text
 React UI (clinician / site administrator)
      |  HTTPS JSON, bearer session token
      v
 FastAPI node (backend/app)  ---------------------------------------------+
   routes: auth, overview, patients/visits/assessments, consortium,       |
           model-versions, audit                                          |
   services: clinical_service      consortium_service                     |
      |    (assessment on this node)     |  (training runs, background)   |
      v                                  v                                |
 SQLite node DB                  Aggregation server (ml/federated)        |
 users, sessions, patients,        |  global model + SCAFFOLD control c   |
 visits, assessments, audit_log    |                                      |
                                   v                                      |
                 Site nodes: Hospital A | Hospital B | Hospital C          |
                 local records (CSV) -> local training (optional DP-SGD)   |
                 -> egress guard -> delta_w, delta_c, n, metrics only      |
                                   |                                      |
                                   v                                      |
                 Aggregation -> evaluation per site -> release gate        |
                                   |                                      |
                                   v                                      |
                 Model registry (JSON artefact, SHA-256 + HMAC) <----------+
                 activated version -> preprocessing -> MLP -> probability -> SHAP -> result
```

There is one backend process and one database per node. There are no message queues,
microservices or external services.

## 6. Modules

| Module | Responsibility |
|---|---|
| `ml/data/cohort.py` | The 20 structured parameters of PRD 4.3 (units, ranges, required flags); synthetic three-site cohort with scanner bias, cognitive reserve, missing values and 24-month conversion labels; synthetic demo patients |
| `ml/data/adni.py` | Real ADNI baseline cohort from the ADNIMERGE2 tables: feature mapping, 24-month conversion labels, FreeSurfer calibration, whole ADNI sites grouped into the three nodes |
| `ml/data/preprocessing.py` | ICV adjustment; ComBat-style site harmonisation (age and sex effects kept); standardisation; missing-value flags; missing-data refusal. Fitted from per-site sums only |
| `ml/models/tabular_mlp.py` | One-hidden-layer MLP (32 units), no BatchNorm |
| `ml/federated/federation.py` | Site nodes, local training (FedAvg / FedProx / SCAFFOLD, optional DP-SGD), aggregation, per-site evaluation, fairness counts, local-only comparison, release gate |
| `ml/federated/egress.py` | Allow-list check of every payload before it leaves a site |
| `ml/federated/privacy.py` | `dp_sgd_epsilon`: Renyi-DP accountant for DP-SGD (plus the older update-noise functions) |
| `ml/explainability/shapley.py` | Shapley values by sampled feature orderings; ranking; plain-language summary |
| `ml/evaluation/clinical_metrics.py` | PR-AUC, recall at specificity 0.70, balanced accuracy, recall per education band and sex |
| `ml/model_registry.py` | Artefact storage, hashing, signing, release status, activation, roll back, verified loading |
| `backend/app/core/` | Settings, SQLite schema, sessions and password hashing, audit chain, first-start seeding |
| `backend/app/services/clinical_service.py` | Patients, visits, assessment (inference + SHAP), feedback, report |
| `backend/app/services/consortium_service.py` | Sites overview, training runs in a background thread, run reports |
| `frontend/src/pages/` | Overview, Patients, PatientWorkspace (assessment screen), Training, Sites, ModelVersions, Reports |

**Earlier research track (kept, not used by the clinical interface).** The 3D-MRI CNN,
clinical/MRI fusion model, Grad-CAM, the FedAvg coordinator with gRPC transport, and their
REST endpoints (`/api/training`, `/api/federated`, `/api/explainability`, `/api/models`,
`/api/datasets`, `/api/status`) are unchanged. Raw MRI modelling is out of scope for version 1
of the PRD (section 7.3), so these modules are not part of the product workflow. Their tests
still run.

## 7. Federated learning workflow

One training run (`run_federation` in `ml/federated/federation.py`):

1. **Harmonisation.** Each site sends three sets of sums: `X^T X` and `X^T y` for brain volumes
   against age and sex; residual counts, sums and squares; and feature moments. The server turns
   them into the frozen preprocessing parameters. No row leaves a site.
2. **Initialise** the global model (fixed seed). For SCAFFOLD the server control variate `c` and
   each site's `c_i` start at zero.
3. **Each round:**
   - the server sends the global weights `w` (and `c`);
   - each site runs SGD on its own training split for the configured local epochs. Class-weighted
     loss handles the minority class. With **SCAFFOLD** each gradient step is corrected by
     `- c_i + c`; with **FedProx** a proximal term `mu (y - w)` is added; with **DP-SGD** each
     patient's gradient is clipped to `C` and Gaussian noise `N(0, (sigma C)^2)` is added to the
     batch sum;
   - the site builds its payload `{delta_w, delta_c, n, train_loss, local_steps}`, the egress
     guard checks it, and it is sent;
   - the server aggregates: `w <- w + sum_k (n_k / n) delta_w_k`, and for SCAFFOLD
     `c <- c + (1/K) sum_k delta_c_k`;
   - each site scores the new model on its held-out split and reports only metrics.
4. **After the last round:** the decision threshold is set to the sample-weighted average of the
   sites' specificity-0.70 thresholds; sites report true-positive counts per education band and
   sex; each site's epsilon is computed; each site also trains a model on its own data alone for
   comparison.
5. **Release gate:** the version is *released* only if every site's held-out score is within
   0.02 of the active version's score and every site's epsilon is at most 5 (NFR-05).
   Otherwise it is stored as *rejected* and cannot be activated.

Measured on the synthetic cohort (progression task, 10 rounds, 5 seeds,
`python -m scripts.compare_aggregation`):

| | Consortium PR-AUC, DP-SGD (epsilon <= 4.2) | Consortium PR-AUC, no DP |
|---|---|---|
| FedAvg | 0.698 +/- 0.057 | 0.720 +/- 0.038 |
| FedProx | 0.698 +/- 0.057 | 0.721 +/- 0.038 |
| SCAFFOLD | 0.691 +/- 0.053 | 0.716 +/- 0.034 |

SCAFFOLD and FedAvg are effectively tied here, which matches the PRD's own finding that site
harmonisation removes most of the drift SCAFFOLD corrects. Federation helps the smallest site
(Hospital C) by +5 to +11 PR-AUC points over training alone with DP, and +3 to +4 without.
These are synthetic-data numbers.

### Results on ADNI

Built with `python -m scripts.build_adni_cohort` from the ADNIMERGE2 tables (download of
2 Oct 2026): one baseline row per participant, 2,957 participants from 73 ADNI sites. Whole
ADNI sites are grouped into the three nodes (1,478 / 986 / 493 participants from 30 / 26 / 17
sites). Definitions are in `ml/data/adni.py`.

| ADNI phase | CN | MCI | AD | MCI converted by 24 m | MCI stable at 24 m | MCI, follow-up < 24 m |
|---|---|---|---|---|---|---|
| ADNI1 | 229 | 397 | 193 | 141 | 197 | 59 |
| ADNIGO | 1 | 128 | 0 | 7 | 104 | 17 |
| ADNI2 | 293 | 341 | 148 | 70 | 218 | 53 |
| ADNI3 | 378 | 242 | 73 | 18 | 146 | 78 |
| ADNI4 | 302 | 184 | 48 | 13 | 15 | 156 |
| **Total** | **1,203** | **1,292** | **462** | **249** | **680** | **363** |

The progression task uses the 929 MCI participants with a 24-month outcome (26.8 % converters,
so a random model has PR-AUC about 0.27). Missing at baseline: MoCA 60 %, CSF 46 %, MRI
volumes 35 %, plasma p-tau217 100 % (not in the extracted tables).

Progression task, 10 rounds, 5 seeds, mean +/- std of held-out PR-AUC (`python -m
scripts.compare_aggregation --data sites`). Brackets: gain over the same node training alone,
in points.

| | DP-SGD (epsilon <= 4.2) | Hospital A | Hospital B | Hospital C | No DP | Hospital A | Hospital B | Hospital C |
|---|---|---|---|---|---|---|---|---|
| FedAvg | 0.689 +/- 0.044 | 0.680 (+1.4) | 0.690 (+9.7) | 0.712 (+3.3) | 0.752 +/- 0.030 | 0.735 (+1.6) | 0.780 (+5.3) | 0.743 (+2.9) |
| FedProx | 0.690 +/- 0.046 | 0.684 (+1.8) | 0.688 (+9.5) | 0.717 (+3.8) | 0.751 +/- 0.030 | 0.732 (+1.3) | 0.780 (+5.3) | 0.741 (+2.7) |
| SCAFFOLD | 0.706 +/- 0.033 | 0.700 (+3.4) | 0.708 (+11.5) | 0.716 (+3.7) | 0.745 +/- 0.028 | 0.732 (+1.3) | 0.772 (+4.5) | 0.726 (+1.2) |

Recall on converters at specificity 0.70 (SCAFFOLD): 0.843 +/- 0.089 with DP, 0.895 +/- 0.050
without. Both PRD targets (PR-AUC >= 0.70, recall >= 0.80 at specificity 0.70) are met by
SCAFFOLD with DP on average, with wide seed-to-seed spread (test sets of about 190 MCI
participants). Every node gains from federation; the gain is largest with DP, where each node's
own data is too small to train well under noise. The education fairness gap cannot be judged:
ADNI participants are highly educated and the "< 12 years" band holds one converter per test split.
The staging task (CN / MCI / AD) was not run on ADNI.

## 8. Explainable AI workflow

For an assessment (`clinical_service.run_assessment`):

1. The visit's values plus the patient's sex, education and age at the visit form the record.
2. Missing-data rules (FR-08): age, sex, education and MMSE are required; volumes need an ICV;
   if more than 50 % of the 19 model inputs are missing, the assessment is refused.
3. The record is ICV-adjusted, harmonised with this site's frozen parameters, standardised, and
   missing values are flagged.
4. The MLP gives class probabilities. For progression, `p(convert)` is compared with the
   version's decision threshold ("elevated" or "lower" risk). **Confidence** is the distance of
   the estimate from that threshold on a 0 to 1 scale. It is not a calibrated certainty.
5. **SHAP:** each clinical feature is one player. Switching a feature off replaces its inputs
   with those of the reference patient, the consortium average. Shapley values are estimated from
   128 sampled orderings (antithetic pairs, fixed seed). The contributions sum exactly to
   `p(this patient) - p(average patient)`.
6. If SHAP fails or the contributions do not add up, the assessment is **withheld** (FR-10).
7. The result stores the ranked contributions, a plain-language summary, the missing values, the
   model version and its hash, and the latency. The clinician can record agree / uncertain /
   disagree, export an HTML report, correct values, or preview a what-if without saving.

SHAP describes what the model weighted. It does not establish medical causation.

## 9. Privacy approach

| Stays at the site | Crosses the boundary |
|---|---|
| Patient rows, codes, visit values | Weight updates `delta_w` |
| Assessments, feedback, audit log | SCAFFOLD control-variate updates `delta_c` |
| The SCAFFOLD site control variate `c_i` | Training sample count |
| | Aggregate metrics (known names, numbers only) and per-group counts |
| | Harmonisation sums (counts, sums, `X^T X`, `X^T y`) |

What is real and what is simulated:

* **Egress guard (real, in code).** `ml/federated/egress.py` rejects any payload with unknown
  keys, strings, patient rows, arrays of an unexpected shape or non-finite values. Tests insert
  canary identifiers into all three cohorts and check that none appears in the recorded traffic.
* **DP-SGD (real).** Per-patient clipping and Gaussian noise. Epsilon comes from the Renyi-DP
  bound of the sampled Gaussian mechanism. The bound assumes Poisson sampling, while training uses
  shuffled fixed-size batches, the usual approximation. Default settings: noise 1.8, clip 1.0,
  batch 16, 10 rounds, epsilon between 2.2 and 4.2 per site at delta = 1e-5.
* **Model artefacts** contain weights, preprocessing statistics and a reference vector of zeros,
  with no patient rows. A test checks this.
* **Simulated:** the three hospitals run in one process, so the trust boundary is enforced in
  code, not by separate machines or a network. There is no TLS, no encryption at rest and no
  secure aggregation.

## 10. Technology stack

| Layer | Used | PRD choice / note |
|---|---|---|
| Frontend | React 18, TypeScript, Vite, lucide-react icons; charts are plain SVG | As PRD (Recharts not needed) |
| Backend | FastAPI, Pydantic, Uvicorn | As PRD |
| ML | PyTorch, NumPy, pandas, scikit-learn (metrics, splits) | As PRD |
| Federation | Own in-process implementation | PRD: Flower. Not used, to keep the prototype to one process |
| DP | Own per-sample clipping + RDP accountant | PRD: Opacus. Not added as a dependency |
| Explainability | Own Shapley sampling | PRD: SHAP library. Same method, no extra dependency |
| Storage | SQLite (one file per node), JSON artefacts | PRD: PostgreSQL 15 |
| Auth | Local accounts, PBKDF2 passwords, session tokens | PRD: Keycloak/OIDC with MFA |

## 11. Database and API

**SQLite tables** (`backend/app/core/database.py`): `users`, `sessions` (token hash + expiry),
`patients` (code, sex, birth year, education, consent flags), `visits` (date, recorded stage,
measurements as JSON), `assessments` (inputs snapshot, result JSON, feedback), `audit_log`
(hash chain).

**Files** under `FEDXAI_DATA_DIR` (default `data/`): `sites/<site>/records.csv` (synthetic
cohorts), `registry/index.json` and `registry/<version>.json` (model artefacts),
`runs/<run>.json` (training reports).

**Endpoints** (all under `/api`, all except login need `Authorization: Bearer <token>`;
interactive docs at `http://localhost:8000/docs`):

| Method | Path | Role | Purpose |
|---|---|---|---|
| POST | `/auth/login`, `/auth/logout`; GET `/auth/me` | any | Session |
| GET | `/overview` | any | Dashboard summary |
| GET | `/features` | any | Parameters with units and ranges |
| GET / POST | `/patients` | any | List and search / register |
| GET | `/patients/{id}` | any | Patient with visits and assessments (logged) |
| POST | `/patients/{id}/visits`; PUT `/visits/{id}` | any | Record / correct a visit |
| POST | `/visits/{id}/assessments` | any | Run and store an assessment |
| POST | `/visits/{id}/what-if` | any | Assess edited values without saving |
| POST | `/assessments/{id}/feedback` | any | agree / uncertain / disagree |
| GET | `/assessments/{id}/report` | any | HTML report download |
| GET | `/consortium/sites`, `/consortium/runs`, `/consortium/runs/{id}` | any | Sites and runs |
| POST | `/consortium/runs`, `/consortium/runs/{id}/stop` | ADMIN | Start / stop training |
| GET | `/model-versions`; POST `/model-versions/{id}/activate` | any / ADMIN | Registry; activate or roll back |
| GET | `/audit`, `/audit/verify` | ADMIN | Audit log and chain check |

Errors use FastAPI's `{"detail": "..."}` format: 400 invalid value, 401 not signed in, 403
wrong role, 404 not found, 409 conflict (run already running, version not released), 422
assessment refused or withheld.

## 12. User workflow

1. **Site administrator signs in** and opens *Federated training*. They choose the task,
   aggregation, participating sites, rounds and DP settings, then start the run.
2. They watch round-by-round held-out PR-AUC per site. The run ends with a report: per-site
   results, gain over training alone, recall by education band and sex, epsilon, release-gate
   checks.
3. In *Model versions* they **activate** the released version. Assessments use it from then on.
   Any earlier released version can be restored with *Roll back*.
4. **Clinician signs in**, opens *Patients*, registers a patient or picks one, and records a visit
   (measurements with units; anything not measured is left blank).
5. On the assessment screen they **run the assessment**. The left pane shows the estimate,
   threshold, confidence, SHAP bars and plain-language summary. The right pane shows the
   patient's own values and their change over time.
6. They record **agree / uncertain / disagree** with an optional note, **export the report**,
   and can correct values or preview a what-if.
7. *Reports* holds every run's training summary (JSON download). The administrator can also
   view the **audit log** and verify its hash chain.

## 13. Installation

Requirements: Python 3.11+, Node.js 18+.

```bash
git clone <repository-url> FedXAI && cd FedXAI
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                    # optional; defaults work for development
cd frontend && npm install && cd ..
```

## 14. Running

```bash
# Backend (creates data/fedxai_node.db, the synthetic cohorts and the demo accounts on first start)
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# Frontend (second terminal)
cd frontend && npm run dev          # http://localhost:5173
```

Sign in as `admin` (site administrator) or `dr.rao` (clinician). The password is the value
of `FEDXAI_DEMO_PASSWORD` (default `fedxai-demo`) when the node first starts. To add accounts:
`python -m scripts.create_user <username> "<full name>" CLINICIAN|ADMIN`.

A new node has no active model. Train one as `admin` (about 10 seconds), activate it, then
assess patients as `dr.rao`.

**Real ADNI data (optional).** With ADNI access, download *ADNIMERGE2* (ARC Builder, Study
Files) and put `ADNIMERGE2.tar.gz` in `download/`, then:

```bash
pip install pyreadr
python scripts/extract_adnimerge.py download/ADNIMERGE2.tar.gz DXSUM REGISTRY PTDEMOG MMSE MOCA ADAS CDR FAQ NEUROBAT APOERES UPENNBIOMK_ROCHE_ELECSYS UCSFFSX UCSFFSX51 UCSFFSX6
mkdir -p data/adni && unzip -o download/adni_tables.zip -d data/adni
python -m scripts.build_adni_cohort           # writes data/sites/<node>/records.csv
```

Restart the backend and train a new model; models trained on the synthetic cohort carry its
harmonisation parameters and should not be used on ADNI records. Delete `data/sites/` to go back
to the synthetic cohort. `data/adni/` and `data/sites/` are git-ignored: ADNI data must not be
committed or shared outside the ADNI data use agreement.

Other commands:

```bash
python -m scripts.compare_aggregation --seeds 5          # FedAvg vs FedProx vs SCAFFOLD, with DP
python -m scripts.compare_aggregation --seeds 5 --no-dp
python scripts/generate_pdf.py                           # PROJECT_REPORT.md -> FedXAI_Project_Report.pdf
```

## 15. Testing

```bash
python -m pytest tests -q                  # 113 tests, about 75 s on a laptop CPU
cd frontend && npx tsc --noEmit && npm run build
python -m scripts.ui_smoke_test            # browser walk-through; needs both servers and Playwright
```

The structured-feature pipeline is covered by these files:

| File | Covers |
|---|---|
| `test_cohort_preprocessing.py` | Reproducible cohort, conversion rate, ICV adjustment, harmonisation removes the site offset, missing-data rules |
| `test_egress_guard.py` | Allow-list accepts valid payloads and rejects nine kinds of leak; canary identifiers never appear in recorded traffic |
| `test_federated_scaffold.py` | SCAFFOLD equals FedAvg in round 1 and differs after; sample-weighted aggregation; payload contents; accountant behaviour; release gate rejects non-DP models and compares against the active version |
| `test_shap_and_registry.py` | Shapley values match the closed form for a linear model, add up and are deterministic; activation and roll back; rejected versions cannot be activated; tampered or wrongly signed artefacts are refused; artefacts hold no patient data; two nodes give identical output |
| `test_adni_cohort.py` | ADNI builder on hand-made ADNI-shaped tables: 24-month labels, baseline matching and screening window, "not done" codes, Elecsys clipping, failed segmentations, FreeSurfer calibration, whole sites per node |
| `test_clinical_api.py` | Sign-in required; role checks; full assessment workflow under 5 s; what-if stores nothing; missing-data refusal; range validation; no result without explanation; audit chain detects an edit |

The 71 tests of the earlier research track also still pass.

## 16. Known limitations

* **ADNI is one study, not three hospitals.** The ADNI results come from one protocol with
  central quality control, split by site; real hospitals differ more. Baseline features only;
  plasma p-tau217 is absent; MoCA, CSF and MRI are often missing. FreeSurfer releases are put
  on one scale using cognitively normal participants of all nodes, a step done before the
  federation rather than inside it. The synthetic cohort remains the default for development.
* **One process.** The hospitals are simulated in-process; there is no Flower, gRPC or network
  boundary for the structured pipeline.
* The decision threshold and "recall at specificity 0.70" are chosen on the same held-out split
  they are reported on, which is optimistic.
* Probabilities are not calibrated, and "confidence" is a margin from the threshold.
* The fairness gap is measured on small test groups (about 20 converters per education band) and
  is noisy.
* Harmonisation is location/scale only (no empirical-Bayes shrinkage); a site unknown to the
  model is not harmonised.
* SQLite without encryption at rest; no HTTPS configuration; no multi-factor login; accounts are
  created by script, and there is no account management screen.
* The legacy endpoints of the research track are still exposed. With `REQUIRE_AUTH=false` (the
  default) they are open. The legacy email-OTP route returns the code in its response when SMTP is
  not configured. The clinical interface does not use these endpoints.
* No scheduler for training rounds (FR-24), no FedNova, no secure aggregation.

## 17. Future work

In PRD order:

1. External validation on a second cohort (OASIS, or NACC), and longitudinal features from follow-up visits.
2. Separate processes per site with Flower transport and per-site PostgreSQL (phases 0 and 5).
3. FedNova step normalisation, since the sites take 22, 16 and 7 local steps per epoch.
4. A packet-capture "nothing leaks" demonstration over a real network (phase 6).
5. Privacy-utility curve over epsilon in {1, 3, 5, inf} and a membership-inference check (phase 9).
6. Patient application: upload, OCR, confirmation, deletion, no risk figure (phase 8).
7. Health assistant with safety router and a self-hosted language model (phase 11).
8. Keycloak/OIDC with MFA, HTTPS, encryption at rest, scheduled rounds (phase 12).
9. Retire the legacy 3D-MRI endpoints from the API.

## Project structure

```text
FedXAI/
├── backend/app/
│   ├── main.py                    FastAPI app, middleware, routers, first-start seeding
│   ├── core/                      config, database, sessions, audit, seed, security (legacy tokens)
│   ├── api/routes/                auth, overview, clinical, consortium, model_versions, audit_log
│   │                              + legacy: training, federated, explainability, models, datasets, status, health
│   ├── services/                  clinical_service, consortium_service + legacy services
│   └── schemas/                   legacy Pydantic schemas
├── ml/
│   ├── data/                      cohort.py, preprocessing.py + legacy MRI datasets
│   ├── models/                    tabular_mlp.py + legacy MRI / clinical / fusion networks
│   ├── federated/                 federation.py, egress.py, privacy.py + legacy coordinator and gRPC transport
│   ├── explainability/            shapley.py + legacy Grad-CAM / occlusion explainer
│   ├── evaluation/                clinical_metrics.py, metrics.py
│   └── model_registry.py
├── frontend/src/
│   ├── pages/                     Login, Overview, Patients, PatientWorkspace, Training, Sites, ModelVersions, Reports
│   ├── components/                ShapChart, LineChart, RunReport, ValuesForm, Common, format
│   ├── services/api.ts            typed API client and session storage
│   └── types/index.ts
├── scripts/                       compare_aggregation, create_user, ui_smoke_test, generate_pdf + legacy scripts
├── tests/                         pytest suite
├── docs/SRS_GAP_ANALYSIS.md       requirement-by-requirement mapping
├── PROJECT_REPORT.md              project report (source of FedXAI_Project_Report.pdf)
└── REQUIREMENTS.md                delivery phases and status
```

## Disclaimer

FedXAI is a clinical decision-support research prototype. It is not certified under CDSCO, FDA
or MDR and must not be used for clinical decisions. It does not diagnose and does not disclose
anything to a patient. Diagnosis, treatment and communication remain with the treating
clinician. Differential privacy gives a bounded, quantified guarantee, not anonymity.

## License

MIT

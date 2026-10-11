# FedXAI: folder structure and how the model works

A guide to where everything lives in the repository and what happens, step by step, when the
model is trained, released, used for a patient, and rolled back. For setup and results, see the
[README](../README.md); for the roles and rules, [GOVERNANCE.md](GOVERNANCE.md); for a dated log of
the work done so far, [ACTIVITY.md](ACTIVITY.md).

---

## 1. The big picture

FedXAI predicts whether a patient with **mild cognitive impairment (MCI)** will progress to
**Alzheimer's dementia within 24 months** (task `progression`). A second task, `staging`, sorts
patients into normal cognition, MCI or Alzheimer's dementia, and checks the pipeline end to end.

Three hospitals train **one shared model** without ever sending patient records to each other.
Each hospital keeps its data, trains on it locally, and sends only model updates and summary
numbers. Every prediction comes with a SHAP explanation of which measurements pushed the risk up
or down.

```mermaid
flowchart TB
    subgraph A["Hospital A (node)"]
        A1[(Patient records<br/>stay here)] --> A2[Local training<br/>DP-SGD]
    end
    subgraph B["Hospital B (node)"]
        B1[(Patient records<br/>stay here)] --> B2[Local training<br/>DP-SGD]
    end
    subgraph C["Hospital C (node)"]
        C1[(Patient records<br/>stay here)] --> C2[Local training<br/>DP-SGD]
    end
    A2 -- "weight updates + counts only<br/>(checked by the egress guard)" --> S[Server: aggregate FedAvg]
    B2 -- " " --> S
    C2 -- " " --> S
    S -- "new global model" --> A2 & B2 & C2
    S --> R[(Model registry<br/>signed versions)]
    R --> I[Assessment at a hospital:<br/>risk + SHAP explanation]
```

In this project the three hospitals run **inside one process**. This is a simulation: each
"hospital" only ever reads its own records, and the server code only sees what the hospitals send.
With real ADNI data, the three nodes are made of whole ADNI sites (30 / 26 / 17 sites).

---

## 2. Folder structure

```
FedXAI/
├── app/                          all application code
│   ├── backend/                  FastAPI web server (one hospital's "clinical node")
│   │   ├── main.py               creates the app, security middleware, starts the scheduler
│   │   ├── api/routes/           HTTP endpoints, one file per area
│   │   │   ├── auth.py               sign in / sign out
│   │   │   ├── clinical.py           patients, visits, MRI scans, assessments, feedback, reports
│   │   │   ├── consortium.py         sites, federated training runs, remote training cycles
│   │   │   ├── model_versions.py     scoped versions; activation request, roll back, revoke
│   │   │   ├── federation.py         Site Agent heartbeat, federation policy, public key, revocations
│   │   │   ├── reports.py            role-scoped reports (global / hospital / clinical)
│   │   │   ├── overview.py           dashboard numbers
│   │   │   ├── audit_log.py          tamper-evident audit log
│   │   │   └── health.py             "is the server up?"
│   │   ├── services/             the logic behind the routes
│   │   │   ├── clinical_service.py   run an assessment: load active model -> predict -> SHAP
│   │   │   ├── consortium_service.py hospitals and their state, participation, training runs, scheduler
│   │   │   ├── federation_service.py control plane: policy, heartbeats, agent identity
│   │   │   ├── site_agent_service.py runs each hospital's Site Agent (checks, heartbeat)
│   │   │   ├── lifecycle_service.py  the one validated path for activation, rollback, revocation
│   │   │   ├── report_service.py     builds the role-scoped reports
│   │   │   ├── remote_service.py     remote training cycles exchanged as files
│   │   │   └── scan_service.py       MRI scans stored per visit, measured with FastSurfer
│   │   ├── core/                 shared building blocks
│   │   │   ├── config.py             settings (FEDXAI_* environment variables)
│   │   │   ├── database.py           SQLite: accounts, patients, visits, assessments, audit
│   │   │   ├── sessions.py           login sessions (user carries role, hospital, permissions)
│   │   │   ├── permissions.py        roles -> permissions, hospital scope checks
│   │   │   ├── audit.py              append-only, hash-chained audit log (with request ids)
│   │   │   ├── security.py           tokens for the gRPC transport
│   │   │   └── seed.py               first start: demo accounts and demo patients
│   │   └── schemas/              request/response shapes
│   │
│   ├── frontend/                 React + TypeScript user interface (Vite)
│   │   └── src/
│   │       ├── App.tsx               navigation; super admin, hospital admin and clinician menus
│   │       ├── services/api.ts       every call to the backend
│   │       ├── types/index.ts        data types shared by the pages
│   │       ├── pages/                one file per screen
│   │       │   ├── Login.tsx
│   │       │   ├── Overview.tsx, ClinicianOverview.tsx   dashboards (admin / clinician)
│   │       │   ├── Patients.tsx, PatientWorkspace.tsx    patient list; visit + assessment screen
│   │       │   ├── Assessments.tsx                       clinician assessments and reports
│   │       │   ├── Training.tsx, GeneralModel.tsx        start and watch federated training
│   │       │   ├── Sites.tsx                             all hospitals (super admin); own hospital's operations (hospital admin)
│   │       │   ├── ModelVersions.tsx                     versions, activation checks, roll back, revoke; own results (hospital admin)
│   │       │   └── Reports.tsx                           federation, hospital and clinician reports; audit
│   │       ├── components/           reusable pieces (SHAP chart, scan panel, dialogs, ...)
│   │       └── styles/               CSS
│   │
│   └── ml/                       machine learning (no web code)
│       ├── data/
│       │   ├── cohort.py             the 27 model inputs, units, ranges; synthetic hospitals
│       │   ├── adni.py               builds the real ADNI cohort from the ADNIMERGE2 tables
│       │   ├── mri_regions.py        amygdala volume + 7 cortical thickness measures (FreeSurfer 7)
│       │   ├── longitudinal.py       month-12 "change over time" cohort (experiment)
│       │   └── preprocessing.py      ICV adjustment, site harmonisation, scaling, missing flags
│       ├── models/tabular_mlp.py     the neural network used by the app
│       ├── federated/
│       │   ├── federation.py         one full training run (see section 4)
│       │   ├── egress.py             allow-list for everything that leaves a hospital (incl. heartbeats)
│       │   ├── site_agent.py         Site Agent checks: data readiness, drift, heartbeat
│       │   ├── privacy.py            DP-SGD privacy accounting (epsilon)
│       │   ├── remote.py             training with real remote sites via files
│       │   └── transport/            gRPC client/server for a networked deployment
│       ├── evaluation/
│       │   ├── calibration.py        probability calibration + decision threshold
│       │   └── clinical_metrics.py   PR-AUC, recall, specificity, fairness by group
│       ├── explainability/shapley.py SHAP values + plain-language summary
│       ├── imaging/                  MRI scans: DICOM -> NIfTI, FastSurfer volumes, calibration
│       ├── signing.py                Ed25519 federation key: sign (federation) / verify (hospitals)
│       └── model_registry.py         signed versions, activation, health check, rollback, revocation
│
├── scripts/                      command-line tools
│   ├── build_adni_cohort.py          ADNI tables -> data/sites/<hospital>/records.csv
│   ├── compare_aggregation.py        FedAvg vs FedProx vs SCAFFOLD over many seeds
│   ├── compare_mri_measures.py       did the extra MRI measures help? (paired test)
│   ├── compare_longitudinal.py       did change-over-time features help?
│   ├── tune_dp.py                    choose DP-SGD settings on validation patients
│   ├── site_train.py                 a remote hospital trains on its own CSV
│   └── create_user.py                add a clinician or administrator account
│
├── tests/                        pytest tests (193); one file per area
├── docs/                         report, requirements, security register, this file
├── data/                         created at run time, git-ignored (never committed):
│   ├── adni/                         raw ADNI tables (ADNI data use agreement)
│   ├── sites/<hospital>/records.csv  each hospital's patient table used for training
│   ├── registry/                     model versions (*.json), index.json, revocations.json
│   ├── runs/                         training run reports
│   ├── hospitals.json                hospital membership and state (participation, automation, baselines)
│   ├── agents/<hospital>/            each Site Agent's last checks and drift baseline (stays at the hospital)
│   ├── federation/                   policy, heartbeats, signing keys (back up keys/ with registry/)
│   └── fedxai_node.db                the node's database
├── requirements.txt              Python packages
└── pytest.ini                    test settings (code is imported from app/)
```

---

## 3. What the model looks at: the 27 inputs

| Group | Inputs |
|---|---|
| Demographics | age, sex, years of education (required) |
| Cognitive tests | MMSE (required), MoCA, ADAS-Cog 13, CDR sum of boxes, FAQ, RAVLT immediate recall, RAVLT forgetting |
| Genetics & fluid | APOE e4 alleles, CSF Abeta42, CSF p-tau181, CSF total tau, plasma p-tau217 |
| MRI volumes | hippocampus, entorhinal, ventricles, whole brain, amygdala (all adjusted for head size, ICV) |
| MRI cortical thickness | entorhinal, parahippocampal, fusiform, inferior temporal, middle temporal, precuneus, inferior parietal |

Defined in `app/ml/data/cohort.py`. Each saved model version records its own list of inputs, so
versions trained before the MRI measures were added (19 inputs) keep working.

---

## 4. How a training run works (`app/ml/federated/federation.py`)

```mermaid
sequenceDiagram
    participant H as Each hospital
    participant S as Server
    participant R as Registry
    Note over H: Site Agent readiness check; skipped, paused or blocked hospitals sit out
    Note over H: split own patients 65% train / 15% validation / 20% test
    H->>S: 1. harmonisation sums (counts, sums, sums of squares)
    S->>H: frozen preprocessing (means, stds, site corrections)
    loop 10 rounds
        S->>H: 2. current global model
        Note over H: train 1 epoch locally with DP-SGD
        H->>S: weight update + number of patients
        Note over S: FedAvg: average updates, weighted by patients
        H->>S: test-set metrics of the new model
    end
    H->>S: 3. calibration sums from validation patients
    Note over S: fit calibration + decision threshold
    Note over S: 4. release gate
    S->>R: 5. store signed version (released or rejected)
```

**Step 0, who takes part.** Before a run starts (`consortium_service.start`):
- each hospital's Site Agent checks its data (schema, required values, impossible values, labelled
  patients, record-count change, the active model's inputs). A hospital that fails is **blocked**;
- a hospital whose administrator chose *skip next round* or *pause* sits out; so does one with its
  automation paused, for scheduled runs;
- at least two hospitals must take part, otherwise the run is refused;
- the federation policy is a ceiling: the run uses the stricter of its own and the policy's epsilon
  limit and gate tolerance.

Hospitals that sit out are recorded in the run and the audit log, and are still checked by the
release gate (step 4).

**Step 1, preprocessing that every hospital shares.** For each patient record
(`app/ml/data/preprocessing.py`):
1. **ICV adjustment:** brain volumes are rescaled to a standard head size (1,500 cm³).
2. **Site harmonisation (ComBat-style):** removes the systematic offset of each hospital's
   scanner and lab, after accounting for age and sex.
3. **Standardisation:** each value becomes "how far from the consortium average". A missing value
   becomes 0 plus a "missing" flag, so the model gets 27 values + 27 flags = **54 inputs**.

These parameters are computed from **sums** the hospitals send, never from patient rows, and are
frozen into the model so every hospital processes a patient identically.

**Step 2, federated rounds.**
- The model is a small neural network (`TabularMLP`): 54 inputs → 32 hidden units (ReLU,
  dropout 0.1) → 2 outputs (stable / converts).
- Each hospital trains it on its own training patients with a class-weighted loss, so the rarer
  converters are not ignored.
- **DP-SGD** (differential privacy) clips each patient's gradient (clip 2.0) and adds noise
  (multiplier 1.8), so the update can't reveal any single patient. The privacy cost is reported
  as epsilon; the run must stay at or below 5.
- The server averages the updates (**FedAvg**, the default; FedProx and SCAFFOLD are available).
- Default settings: 10 rounds, 1 local epoch, batch size 16, learning rate 0.05.

**Step 3, calibration.** Raw outputs are turned into honest probabilities (Platt scaling for
progression, temperature scaling for staging). The **decision threshold** is chosen on validation
patients to reach specificity about 0.70. Test patients are never used for this.

**Step 4, release gate.** A new version is **released** only if:
- no member hospital's test score is worse than the currently active version by more than 0.02.
  This covers the hospitals that trained **and** the ones that sat the round out: those score the new
  and the active version on their own test patients (inference only), marked "(did not train)". A
  member whose records cannot be read fails the gate;
- every hospital's privacy budget is epsilon ≤ 5 (or the stricter policy value).

Otherwise it is stored as **rejected** and can never be activated. The gate records which hospitals
it evaluated (`evaluated_sites`).

**Step 5, registry** (`app/ml/model_registry.py`).
- The version is saved as one JSON file containing the weights, the frozen preprocessing, the
  calibration, the threshold and the SHAP reference patient. It contains no patient records.
- Its SHA-256 hash and an **Ed25519 signature** made with the federation's private key go into
  `index.json`; hospitals verify with the public key (`app/ml/signing.py`). Versions from before
  public-key signing carry an HMAC and are still verified that way ("Shared key (older)").
- If this node's key is missing or is not the one a version was signed with, the version shows as
  "Key unavailable": it gives no result and is not rolled back automatically. A new development key is
  never created once the registry holds signed versions.
- Versions are numbered `progression-v1.0`, `v1.1`, …; the December cycle starts a new major
  version.

**What leaves a hospital:** only weight updates, patient counts, aggregate metrics and the
harmonisation and calibration sums. `app/ml/federated/egress.py` checks every outgoing message
against this allow-list and blocks anything else (names, rows, unknown fields).

---

## 5. Model lifecycle: activate, schedule, roll back, revoke

```mermaid
stateDiagram-v2
    [*] --> Training
    Training --> Released: passes release gate
    Training --> Rejected: fails release gate
    Released --> Active: activation request passes every check
    Active --> Withdrawn: roll back (manual, or automatic when it fails to load)
    Withdrawn --> Active: super administrator re-activates deliberately
    Active --> Released: a newer version is activated
    Released --> Revoked: revoked (signed, permanent)
    Active --> Revoked: revoked; the previous trusted version is restored first
```

- **Activation is a request** (`lifecycle_service.py`), by the super administrator or the monthly
  scheduler. It goes ahead only if all six checks pass, otherwise it is refused and audited:
  - release gate;
  - privacy budget under the current policy;
  - not revoked;
  - checked at this hospital: trained or evaluated at the node's own hospital, whose clinicians use it;
  - federation signature;
  - health check.
- **Monthly scheduler** (`consortium_service.py`): on the 30th of each month (the last day in February)
  it retrains each task with the last run's settings, on the hospitals that take part (§4, step 0). A
  released version is put forward for activation through the same checks, unless this node's hospital
  has paused its automation. A run counts as finished only after its baselines, activation request and
  saved record are all done.
- **Rollback**: the active version is marked **Withdrawn** with a reason, and the version it replaced
  is restored after its own health check. It happens manually (*Roll back*, with a reason), or
  automatically by the Site Agent when the active model file can't be loaded during an assessment,
  unless the hospital paused automation.
- **Revocation**: the version is no longer trusted anywhere. The federation signs a revocation
  record, and the registry keeps its own record too, so a revoked version stays revoked even if the
  signing key is later lost or replaced. A revoked version can never be activated, restored or loaded.

Every change is in the tamper-evident audit log. Details: [GOVERNANCE.md](GOVERNANCE.md).

---

## 6. What happens when a clinician runs an assessment

```mermaid
flowchart LR
    V[Visit values<br/>entered by clinician<br/>or measured from MRI] --> M{Too much<br/>missing?}
    M -- "required value missing<br/>or > 50% missing" --> X[Refused with reason]
    M -- no --> P[Frozen preprocessing<br/>ICV, harmonisation, scaling]
    P --> N[Active model version]
    N --> CAL[Calibration]
    CAL --> RISK[Risk + above/below threshold]
    N --> SH[SHAP: contribution<br/>of each measurement]
    SH --> CHK{Contributions add up?}
    CHK -- no --> X2[Result withheld]
    CHK -- yes --> OUT[Result screen + plain-language summary<br/>stored with the model version used]
```

1. `clinical_service.run_assessment` loads the hospital's **active** version for each task. The
   progression model is used only when the visit's diagnosis is MCI.
2. **Missing data:** age, sex, education and MMSE are required. If more than half the inputs are
   missing, the assessment is refused with the reason.
3. The record goes through the **same frozen preprocessing** used in training, then the model,
   then calibration. The result is a probability, compared with the threshold.
4. **SHAP** (`app/ml/explainability/shapley.py`) estimates how much each measurement moved the
   risk compared with the consortium-average patient. With a fixed seed, the same patient always
   gets the same explanation. If the contributions don't add up, no result is shown.
5. The result, its explanation and the model version used are stored. The clinician can record
   agree / uncertain / disagree and export a report. **What-if** re-runs the assessment with
   changed values without storing it.

**MRI scans** (`app/ml/imaging/`, `scan_service.py`): an uploaded DICOM series is converted to
NIfTI and checked for quality. FastSurfer measures the brain volumes, which are mapped onto the
scale the model was trained on and can fill the visit's MRI values. Scans stay in
`data/scans/` on that hospital's node.

---

## 7. Where the data comes from

- **Synthetic (default):** if `data/sites/` is empty, each hospital gets a generated cohort with
  realistic site differences (`cohort.py`).
- **Real ADNI:**
  - `scripts/build_adni_cohort.py` reads the ADNIMERGE2 tables (diagnosis, cognitive tests, CSF,
    plasma, FreeSurfer 7 volumes and thickness);
  - it builds one baseline row per participant and the 24-month outcome for MCI patients;
  - it writes each hospital's `records.csv`, with whole ADNI sites grouped into the three nodes.

  ADNI data is never committed to git.

---

## 8. Results so far (ADNI, test patients, 10 seeds)

| Model | PR-AUC with DP (epsilon ≤ 4.57) | PR-AUC without DP |
|---|---|---|
| Progression, 27 inputs (current) | **0.719 ± 0.057** (recall 0.84 / specificity 0.68) | 0.759 |
| Progression, 19 inputs (before MRI thickness) | 0.694 | 0.727 |
| Staging (balanced accuracy, 5 seeds) | 0.799 ± 0.020 (epsilon ≤ 2.36) | — |

A random model scores PR-AUC ≈ 0.27, because 26.8 % of MCI patients convert. Federation helps the
smaller hospitals most: +10.6 and +13.5 points over training alone. Change-over-time features and
a time-to-conversion model were tested and gave no significant gain.

These are research results on ADNI participants, not clinical findings.

---

## 9. Who can do what

| | Super administrator | Hospital administrator | Clinician |
|---|---|---|---|
| Hospital | none (federation) | one | one |
| Overview, federated and general model training | ✅ | — | Overview only |
| Sites | all hospitals: add, disable, policy | own hospital: Site Agent, automation, participation, readiness, drift | — |
| Model versions | request activation, restore, roll back, revoke | own hospital's deployment and results (read-only) | — |
| Reports | federation-wide | own hospital | assessment reports + model information |
| Patients and assessments | — | — | ✅ (this node's hospital only) |
| Audit log | all | own hospital | — |

The **Site Agent** is a service identity of each hospital, not a person: it checks data readiness,
trains locally, watches for drift and sends a heartbeat (operational status only) to the federation.
Full rules: [GOVERNANCE.md](GOVERNANCE.md).

---

## 10. Quick map: "where do I change…?"

| I want to… | File |
|---|---|
| add or change a model input | `app/ml/data/cohort.py` (+ `adni.py` for ADNI) |
| change training defaults (rounds, DP, learning rate) | `FederationConfig` in `app/ml/federated/federation.py` |
| change the release gate rules | `release_gate` in `app/ml/federated/federation.py` |
| change who takes part in a round | `plan_participation` in `app/backend/services/consortium_service.py` |
| change the Site Agent's checks or thresholds | `app/ml/federated/site_agent.py` |
| change the activation checks | `app/backend/services/lifecycle_service.py` |
| change roles and permissions | `app/backend/core/permissions.py` |
| change the network size | `app/ml/models/tabular_mlp.py` |
| change how a patient is assessed | `app/backend/services/clinical_service.py` |
| change the scheduler or auto-activation | `app/backend/services/consortium_service.py` |
| change rollback behaviour | `app/ml/model_registry.py` |
| change a screen | `app/frontend/src/pages/<Page>.tsx` |
| add a menu item | `app/frontend/src/App.tsx` |

# FedXAI governance: roles, hospitals, Site Agent and the model lifecycle

How FedXAI decides who may do what, at which hospital, and how a model moves from training to use,
and out of use again. Everything below describes the code as it is. File paths are relative to the
repository root.

```
HUMAN GOVERNANCE
      │
SUPER ADMIN  (person: governance, belongs to no hospital, never sees patient records)
      │ requests
FEDERATION CONTROL PLANE  (system: enforces policy, cannot be overridden)
      │  policy · training orchestration · release gate · model registry · signing
      │  activation · rollback · revocation · heartbeats · global audit
      ▼
HOSPITAL NODES  (data / execution plane)
      ├── Hospital Admin   (person: runs one hospital)
      ├── Site Agent       (service identity: bounded local operations)
      ├── Clinicians       (people: patients and assessments)
      └── Local patient data, local preprocessing, training, evaluation, drift monitoring
                │
                └── only approved federated information (egress allow-list) ──▶ FEDERATION
```

Patient data never flows upward into the federation.

## 1. How this maps onto the deployment

One backend process is **hospital A's clinical node** (`FEDXAI_NODE_SITE_ID`, default `hospital_a`).
The same process also hosts the federation control plane, and hospitals B and C are **simulated
in-process**: their records are files under `data/sites/<hospital>/`, and their Site Agents run in
this process. So:

* The node's database (patients, visits, assessments) belongs to hospital A. Its clinical endpoints
  are open only to **clinicians of hospital A** (`require_node_clinician`). Staff of another hospital
  would use that hospital's own node.
* Accounts for every hospital can exist here, so that hospital administrators of B and C can manage
  their hospital's Site Agent and participation, scoped to that hospital.
* A real remote hospital's agent reports over the network with its own token
  (`POST /api/federation/heartbeat`), exactly like the simulated ones.

## 2. Roles and permissions (`app/backend/core/permissions.py`)

| Role | Hospital | Permissions |
|---|---|---|
| `SUPER_ADMIN` | none | `hospital:create`, `hospital:disable`, `hospital:view_all`, `federation:view`, `federation:policy`, `training:start`, `training:view_all`, `model:view_global`, `model:activate`, `model:rollback`, `model:revoke`, `report:view_global`, `audit:view_global`, `agent:view_all` |
| `HOSPITAL_ADMIN` | one | `hospital:view_self`, `agent:view_self`, `agent:manage_self`, `training:view_self`, `training:participate_self`, `training:pause_self`, `model:view_self`, `model:evaluate_self`, `report:view_self`, `audit:view_self` |
| `CLINICIAN` | one | `patient:view_self`, `assessment:create`, `assessment:view_self`, `explanation:view`, `report:view_clinical`, `model:view_active` |
| `SITE_AGENT` | one | `training:execute`, `model:evaluate`, `metrics:submit`, `heartbeat:submit`, `health:submit`, `readiness:report`, `drift:report` |

* Routes depend on **permissions** (`require("model:activate")`), not on role names. The table above
  is the only place that maps roles to permissions.
* A user's hospital comes from their account record (`users.hospital_id`), never from the request.
  `scope_site()` refuses any hospital outside the account's scope with 403.
* The super administrator sees every hospital but does **not** operate a hospital's Site Agent or its
  participation: those belong to that hospital's administrator.
* The frontend only shows what a role can use. **The backend enforces every rule.**

**Migration.** Databases from before this change only allowed `CLINICIAN` and `ADMIN`. On start,
`init_db()` copies the users table: the old `ADMIN` (who ran training, managed hospitals and activated
models for the whole consortium) becomes `SUPER_ADMIN`, and clinicians are assigned to this node's
hospital. Ids are kept, so existing sessions stay valid.

**Development accounts** (password `FEDXAI_DEMO_PASSWORD`, default `fedxai-demo`):

| Account | Role |
|---|---|
| `admin` | super administrator |
| `admin.a` | hospital administrator, hospital A |
| `admin.b` | hospital administrator, hospital B |
| `dr.rao` | clinician, hospital A |

Add more with `python -m scripts.create_user <username> "<name>" CLINICIAN|HOSPITAL_ADMIN|SUPER_ADMIN [--hospital hospital_x]`.

## 3. Hospitals (tenants)

Membership is kept in `data/hospitals.json`, which now also holds each hospital's operational state:

| Field | Meaning |
|---|---|
| `participation` | `ACTIVE` (takes part in rounds) or `PAUSED` (left out until resumed) |
| `skip_next_round` | left out of the next round only, with a reason |
| `automation_enabled` | whether the Site Agent may act on its own (see §5) |
| `record_baseline` | record count at the last successful training (for the readiness check) |
| `last_training`, `last_successful_training` | timestamps |
| `region_id` | reserved for a future Federation → Region → Hospital level; unused |

The super administrator can add, disable and enable hospitals. A disabled hospital is left out of
training and nothing is deleted. Every change is audited.

## 4. Training participation (`ConsortiumService.plan_participation`)

The federation never assumes every hospital is available. Before each round, each requested hospital
is classified:

| Status | When |
|---|---|
| `participating` | active, not skipping, data ready |
| `paused` | the hospital administrator paused participation |
| `skipped` | the hospital administrator skipped this round (cleared only once a round has completed without the hospital; a refused, failed or cancelled start keeps it) |
| `automation_paused` | scheduled round, and the hospital paused its Site Agent's automation |
| `blocked` | the Site Agent's readiness check failed (§6) |

Hospitals that are left out are recorded in the run (`participation`) and in the audit log
(`training_skipped` or `training_blocked`, written only once the run has actually started). This is not
treated as a failure. A run needs at least two participating hospitals, otherwise it is refused.
FedAvg, FedProx, SCAFFOLD, DP-SGD and calibration are unchanged and run over the participating
hospitals. The release gate also covers the member hospitals that sat the round out (§8).

A run is shown as finished only when everything after training is done: the hospitals' baselines, the
scheduler's activation request and the saved run record.

## 5. The FedXAI Site Agent (`app/ml/federated/site_agent.py`, `app/backend/services/site_agent_service.py`)

A bounded local service of one hospital. It is **not** an AI agent and does not use a language model.

**It does:**
* check data readiness before training;
* train and evaluate locally when its hospital takes part (the existing site code in `federation.py`);
* send every outbound payload through the egress guard;
* health-check models;
* detect drift (alert only);
* send a heartbeat;
* roll back a model that fails to load during an assessment, if automation is enabled.

**It never:**
* sends patient records;
* diagnoses or overrides a clinical decision;
* changes federation policy;
* bypasses the release gate;
* signs, publishes or activates a model;
* acts for another hospital.

**Automation.** The hospital administrator can pause it. While paused, the agent keeps checking and
reporting, but does not join scheduled rounds and does not roll back on its own (it records
`automatic_rollback_paused` and the assessment says so). Manual actions stay available.

**Identity.**
* Agents simulated in this process report directly.
* A remote agent authenticates with `Authorization: Bearer <token>` plus
  `X-FedXAI-Agent: <hospital_id>`. Tokens come only from `FEDXAI_AGENT_TOKENS_JSON` and are compared
  in constant time.
* The identity is the hospital the token was issued to. A heartbeat naming another hospital is
  refused (403) and audited, and an agent token is not a user session.

**Heartbeat.** Operational metadata only:

```json
{"kind": "heartbeat", "site_id": "hospital_b", "agent_id": "agent-hospital_b", "agent_version": "1.0",
 "online": true, "current_model_version": {"progression": "progression-v1.2", "staging": null},
 "last_training_time": "...", "last_successful_training": "...",
 "data_readiness_status": "ready", "readiness_issues": [],
 "drift_status": "ok", "drift_signals": [], "drift_features": [],
 "automation_enabled": true, "timestamp": "..."}
```

It is checked against the egress allow-list (`app/ml/federated/egress.py`, kind `heartbeat`):
* fixed statuses, version ids and UTC timestamps;
* failed-check and drift-signal codes from a closed list;
* input names that must be model inputs;
* no free text, no extra keys.

Anything else is blocked (422) and audited as `egress_blocked`.

The federation replies with the hospital's participation state and the revoked versions. Agents in
this process report every `FEDXAI_AGENT_INTERVAL_S` seconds (default 300), and straight away after
training, activation, rollback and revocation.

## 6. Data readiness

Run before every training round, on the hospital's own records:

| Check | Blocks training when |
|---|---|
| Data schema | a model input, `diagnosis` or `converted_24m` column is missing |
| Required values | age, sex, education or MMSE missing in more than 10 % of records |
| Impossible values | any value outside the parameter's accepted range (`cohort.FEATURES`) |
| Labelled patients | fewer than 20 MCI patients with a 24-month outcome, or only one outcome |
| Record count | the count changed by more than 50 % since the last training, until the administrator confirms it |
| Active model's inputs | the active model needs an input the records do not have |
| Missing values | over 50 % of inputs missing overall: a **warning**, not a block |

* A blocked hospital is left out of the round, with the reason recorded and reported.
* The detailed results stay at the hospital: only its administrator sees them, on Hospital operations.
* The federation receives the status and the names of the failed checks.
* The thresholds are in `AgentPolicy` (one place). The ADNI and synthetic cohorts used today pass every
  check.

## 7. Drift monitoring (alert only)

The agent compares its hospital's data with the profile it saved at the hospital's last successful
training. The profile (input means, spreads and missing shares) stays at the hospital. It looks for:

* **Input distribution:** an input's mean moved by more than 0.25 of its earlier standard deviation.
* **Missing-value pattern:** an input's missing share changed by more than 15 points.
* **Predicted risk** (this node, from its assessments): the mean progression risk of the last 30 days
  differs from the 30 days before by more than 0.10. This needs at least 10 assessments in each period.
* **Clinician disagreement** (this node): more than 30 % of at least 10 recent feedbacks are "disagree".

A drift alert is audited (`drift_detected`), shown to the hospital administrator, and reported in the
heartbeat. **It never triggers a rollback or retraining.** People review it and decide.

## 8. Model lifecycle (`app/backend/services/lifecycle_service.py`, `app/ml/model_registry.py`)

```
TRAINING → EVALUATION → RELEASE GATE → RELEASED → HOSPITAL VALIDATION → ACTIVE
                             └── REJECTED                    ACTIVE → WITHDRAWN (rollback)
                                                       any version → REVOKED
```

* **Authority.** The registry is the only store of lifecycle state. The lifecycle service is the only
  path that changes it, so a super administrator's request, the scheduler and a Site Agent's automatic
  rollback are all validated and audited the same way.
* **Release gate:** no member hospital's held-out score may drop more than the tolerance below the
  active version, and every hospital's epsilon must be within the privacy budget. Each result is
  audited (`release_gate_passed` / `release_gate_failed`).
  * Hospitals that trained are compared as before.
  * Member hospitals that sat the round out (paused, skipping, blocked) are compared too: the new and
    the active version are scored on their own held-out patients, inference only, nothing trains. The
    check is marked "(did not train)".
  * A member whose records cannot be read cannot be shown to be no worse off, so the gate fails. To
    release without it, disable the hospital first.
  * The gate records which hospitals it evaluated (`evaluated_sites`).
* **Hospital validation:** each hospital's own comparison inside the gate, shown per hospital on Model
  versions.
* **Activation is a request.** It succeeds only if all of these pass:
  * release gate passed;
  * every hospital's epsilon within the *current* policy;
  * not revoked;
  * trained or evaluated at this node's hospital, whose clinicians would use it;
  * file hash and federation signature valid;
  * health check (loads and returns valid probabilities).

  Otherwise it is refused and audited (`model_activation_rejected`). There is no override path. The
  monthly scheduler uses the same request: a version that fails is not activated, and the current one
  stays. The scheduler also does not activate anything while this node's hospital has paused its
  Site Agent's automation; the version stays released for an administrator to activate.
* **Rollback** means returning to a previous trusted model. It is triggered by an administrator (with a
  reason) or automatically when the active artefact cannot be loaded during an assessment. The active
  version is withdrawn, and the version it replaced is restored after its own health check (or the
  newest earlier trusted one). It is audited with the old version, the new version and the reason.
* **Revocation** means "this version must no longer be trusted":
  * the super administrator revokes with a reason;
  * if the version is active, the previous trusted version is restored first (audited as a rollback);
  * the federation then appends a signed record (`version_id`, `sha256`, `revoked_at`, `reason`,
    `issued_by`, signature) to `data/registry/revocations.json`.

  A revoked version can never be activated, restored or loaded. Hospitals verify each record with the
  public key; a record without a valid federation signature is ignored and shown as invalid. The
  registry also keeps its own record of each revocation, so a revoked version stays revoked even if
  the key that signed the revocation is later lost or replaced.

## 9. Model signing (`app/ml/signing.py`)

* The federation signs each artefact's SHA-256 with an **Ed25519 private key**. Every node verifies with
  the **public key**, so a hospital cannot forge a model or a revocation.
* Keys come from:
  * `FEDXAI_SIGNING_PRIVATE_KEY_FILE`, on the federation node only;
  * `FEDXAI_SIGNING_PUBLIC_KEY_FILE`, on every node.
* In development a key pair is created on first use in `data/federation/keys/` (git-ignored), but only
  while nothing in the registry is signed with one. After that a missing key is reported ("Key
  unavailable"), never silently replaced: back up `data/federation/keys/` with `data/registry/`.
* A version that this node cannot verify because the key is missing, or is not the key it was signed
  with, gives no result and is not rolled back automatically: it is a setup problem, not a faulty model.
* `GET /api/federation/public-key` serves the public key.
* Versions registered before this change carry the older shared-key HMAC. They are still verified that
  way and shown as "Shared key (older)".

## 10. Federation policy

`GET/PUT /api/federation/policy` holds the privacy budget, the release-gate tolerance, and whether a
scheduled run's model is activated automatically (still subject to every activation check). The
platform limits (epsilon ≤ 5, tolerance ≤ 0.02) can only be **tightened**: a looser value is refused.
The policy is a ceiling for every run: a run (or script) that asks for a stricter epsilon or tolerance
keeps its own value.
Each change is audited with its before and after values.

## 11. Audit

Every control-plane action is recorded in the hash-chained audit log (`app/backend/core/audit.py`), with:
* actor and role;
* hospital (`hospital_id`);
* target;
* result or reason where they apply;
* a **request id**, also returned in the `X-Request-ID` response header, so all entries one request
  caused can be found together.

| Area | Recorded events |
|---|---|
| Hospitals | added, disabled, enabled |
| Training | started, skipped, blocked, completed, failed |
| Models | release gate passed/failed, activated, activation refused, rolled back, revoked |
| Site Agent | automation paused/resumed, participation changes, data readiness changed, record count confirmed, drift detected/cleared |
| Security | egress blocked, agent identity rejected, policy changed |

A hospital administrator reads only their hospital's entries. Only the super administrator can verify
the whole chain.

## 12. Reports (`app/backend/services/report_service.py`)

| Endpoint | Who | Contents |
|---|---|---|
| `/api/reports/global` | super administrator | hospitals' participation and agent health, training runs and participation, aggregate and per-hospital results, privacy, release gate, lifecycle, drift alerts, security events, audit summary and chain status |
| `/api/reports/site` | hospital administrator | own training history with own results, readiness, drift, Site Agent activity, local deployment, local audit |
| `/api/reports/clinical` | clinician | active models with consortium results, limitations, how explanations work |

No report contains patient-level data (`test_global_report_holds_no_patient_data`).

## 13. API summary

| Method | Path | Permission |
|---|---|---|
| GET | `/consortium/sites` | any signed-in user; scoped (all / own hospital) |
| GET | `/consortium/sites/{id}` | `hospital:view_all` or own hospital |
| POST | `/consortium/sites/{id}/participation` `{action: participate\|skip\|pause\|resume, reason}` | own hospital's administrator |
| POST | `/consortium/sites/{id}/automation` `{enabled, reason}` | own hospital's administrator |
| POST | `/consortium/sites/{id}/agent/check` | own hospital's administrator |
| POST | `/consortium/sites/{id}/readiness/confirm-records` | own hospital's administrator |
| POST / DELETE | `/consortium/sites`, `/consortium/sites/{id}`, `/consortium/sites/{id}/restore` | `hospital:create` / `hospital:disable` |
| GET | `/consortium/runs`, `/consortium/runs/{id}` | `training:view_all`, or `training:view_self` (own hospital's view of runs it was in) |
| POST | `/consortium/runs` | `training:start` |
| GET | `/model-versions` | scoped: global / own hospital / active only |
| GET | `/model-versions/{id}/activation-checks` | `model:activate` |
| POST | `/model-versions/{id}/activate` | `model:activate` |
| POST | `/model-versions/rollback/{task}` `{reason}` | `model:rollback` |
| POST | `/model-versions/{id}/revoke` `{reason}` | `model:revoke` |
| POST | `/federation/heartbeat` | Site Agent token |
| GET | `/federation/revocations`; `/federation/agent/revocations` | signed-in user; Site Agent token |
| GET | `/federation/public-key` | public |
| GET / PUT | `/federation/policy` | `federation:view` / `federation:policy` |
| GET | `/reports/global`, `/reports/site`, `/reports/clinical` | see §12 |
| GET | `/audit`, `/audit/verify` | `audit:view_global` or `audit:view_self` (scoped); verify: global only |

## 14. Tests

* `tests/test_governance.py` covers:
  * role and tenant scoping;
  * patient records restricted to the node's clinicians;
  * Site Agent identity and scope;
  * heartbeat egress checks;
  * automation pause;
  * skip, pause and readiness blocking of training;
  * record-count confirmation;
  * the two-hospital minimum;
  * tighten-only policy;
  * Ed25519 signatures;
  * activation refused without the release gate or with a bad signature;
  * revocation (and that a forged one is ignored);
  * scoped model views, reports and audit;
  * request ids;
  * the database migration.
* `tests/test_rollback.py` covers rollback.
* `tests/test_model_safety.py` covers the release gate for hospitals that sat a round out, version ids
  in heartbeats, a lost or different federation key, and revocations after a key change.
* The existing suites still pass unchanged, apart from two tests updated to the new rules:
  * the registry tamper test now uses a different public key instead of a different shared key;
  * a version that fails its health check is now refused before activation rather than activated and
    then rolled back.

## 15. Known limits

* The hospitals other than this node are simulated in one process, so the "data plane" boundary is a
  code boundary, not a network one. The heartbeat endpoint and agent tokens are the network path a real
  hospital would use.
* A production node does not yet refuse to start without `FEDXAI_SIGNING_PUBLIC_KEY_FILE`. Adding that
  check changes the startup checks covered by the existing security tests, so it is left for the
  security register.
* Drift on predicted risk and clinician disagreement is measured only at this node, the only one with
  clinical assessments.
* No region level yet; `region_id` is reserved.

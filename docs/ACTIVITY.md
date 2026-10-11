# FedXAI: activity log

What has been done on FedXAI so far, in date order, taken from the repository history. Each entry
names the commit(s) so the details can be looked up with `git show <commit>`. For how the system works
today see [ARCHITECTURE.md](ARCHITECTURE.md); for roles and rules, [GOVERNANCE.md](GOVERNANCE.md).

**Status at the latest entry (5 October 2026):** federated training on real ADNI data across three
hospital nodes, explained predictions for clinicians, role-based governance with a Site Agent per
hospital, signed model versions with a release gate, rollback and revocation. 193 automated tests pass.

---

## Summary

| Period | Phase | Main result |
|---|---|---|
| 24 Aug 2026 | First prototype | Multimodal models, FedAvg, Grad-CAM/SHAP, differential privacy, gRPC federation |
| 1–19 Sep 2026 | Product screens | Patient diagnosis screens, login, real NIfTI and ADNI loaders, clinical design |
| 27 Sep 2026 | PRD v2.2 rebuild | Gap analysis; structured-feature pipeline, clinical node API, clinician and admin screens |
| 2–3 Oct 2026 | Real ADNI data | Three nodes built from ADNI; calibration, tuned DP, MRI thickness; PR-AUC 0.719 with DP |
| 4 Oct 2026 | Merge of local work | `app/` layout, MRI scans, remote cycles, scheduler; model rollback; architecture guide |
| 4 Oct 2026 | Federation governance | Roles, hospital tenancy, Site Agent, signed lifecycle, scoped pages and reports |
| 5 Oct 2026 | Model-safety review | Review of the governance change's effect on the model; six fixes; training output unchanged |

---

## 24 August 2026: first prototype

* **Phases 1–7** (`06ed40a`): multimodal deep learning (clinical + MRI), federated learning with
  FedAvg, and explanations with 3D Grad-CAM and SHAP.
* **Phases 8–9** (`1dba3e0`): differential privacy, validation of model updates, and distributed
  federated learning over gRPC.
* Fix: training cancellation responds during initialisation (`48ed488`).

## 1–19 September 2026: product screens and data loaders

* Patient diagnosis studio, website UI upgrade, sign-in portal and a real NIfTI dataset loader
  (`f0a312b`).
* Real ADNI multimodal dataset compilation, email OTP verification, Google sign-in and federated
  learning improvements (`f1b0ba9`).
* Clinical workstation design and the first project report (`32eb2b2`).

## 27 September 2026: rebuild against PRD v2.2 (PR #1)

* **Gap analysis** of the code against the requirements document PRD v2.2
  (`c1ea9b4`, [SRS_GAP_ANALYSIS.md](SRS_GAP_ANALYSIS.md)).
* **Structured-feature pipeline:** the model works on clinical measurements and MRI volumes per
  visit; SCAFFOLD added next to FedAvg and FedProx; the clinical node API with patients, visits,
  assessments and an audit log (`9a38363`).
* **Screens** for the clinician and the site administrator following the PRD workflow (`3179e62`).
* Documentation of the system against the PRD, plus helper scripts (`1e426d1`).

## 2–3 October 2026: real ADNI data and a better model (PR #2 and follow-ups)

* **ADNI extraction:** scripts that export the ADNIMERGE / ADNIMERGE2 tables (`68551e4`, `d63a239`,
  `88464ae`, `7f1c133`).
* **Three hospital nodes from real ADNI baseline data**, made of whole ADNI sites, with federated
  results reported (`6d82535`).
* **Model improvements** (`3ecd5be`):
  * a decision threshold chosen on validation patients, never on test patients;
  * federated probability calibration;
  * DP-SGD settings tuned on validation patients within epsilon ≤ 5;
  * fixes to the SHAP explanations.
* FreeSurfer 7 volumes and Fujirebio plasma p-tau217 in the ADNI builder (`d9eedd9`).
* The data notice says when the hospital nodes hold ADNI records (`c339231`).
* Role-specific Sites, Model versions and Reports pages (`2ee0e90`); admin and clinician page
  updates (`8671b04`).
* **Experiments:**
  * change-over-time features on a month-12 cohort (`6e37853`, `e1a04f3`): no significant gain;
  * richer FreeSurfer 7 measures (`88b7ef2`).
* **New model inputs:** amygdala volume and cortical thickness of seven regions, 27 inputs in all
  (`6939178`, `36df977`). PR-AUC with differential privacy rose from **0.694 to 0.719**.

## 4 October 2026: merge of local work, rollback and architecture guide (PR #7)

* Local work imported and merged with `main` (`5c884de`, `5f4ae96`):
  * the code moved under `app/` (backend, frontend, ml);
  * MRI scan upload and measurement with FastSurfer;
  * remote training cycles exchanged as files;
  * the monthly retraining scheduler.
* **Model rollback:** if the active version fails, the previous one is restored, with a reason
  (`a4820ee`). Sites and Model versions stay hidden from clinicians (`2ab31f3`).
* **Architecture guide** with the folder structure and how the model works (`8ea8bdc`,
  [ARCHITECTURE.md](ARCHITECTURE.md)).

## 4 October 2026: federation governance (PR #7)

Commit `c39b404`. Full description in [GOVERNANCE.md](GOVERNANCE.md).

* **Roles:** Super Admin (federation), Hospital Admin (one hospital), Clinician (this node's
  hospital) and the Site Agent (a service identity, not a person). Every route checks permissions,
  and a hospital's scope comes from the account, never the request.
* **Hospital tenancy:** existing databases are migrated (the old admin becomes the Super Admin); demo
  accounts `admin.a` and `admin.b` added. Patient records are only for this node's clinicians.
* **Site Agent** per hospital:
  * data-readiness checks before training (schema, impossible values, labelled patients, record count);
  * alert-only drift monitoring;
  * a heartbeat checked against the egress allow-list;
  * participation controls: participate, skip next round, pause, resume; automation pause.
* **Model lifecycle:**
  * activation is a validated request (release gate, privacy, revocation, signature, health check),
    the same for the Super Admin, the scheduler and automatic rollback;
  * Ed25519 public-key signing of model versions;
  * signed revocation.
* **Pages:** Sites (operations centre), Model versions (lifecycle, signatures, revocation, hospital
  view) and Reports (federation, hospital, clinician).
* Every action is in the audit log with role, hospital and request id.

## 5 October 2026: model-safety review and fixes (PR #7 follow-up)

**Review.** Before and after the governance change, the same training on the real ADNI data
produced a **byte-identical model** (same weights, same metrics). Model quality was unchanged. The
review did find side effects in which hospitals train and which version is used.

**Fixes** (`d5ca522`):
1. Hospitals that sit a round out are still checked by the release gate, on their own held-out
   patients (inference only). A version is never activated at a hospital where it was not checked,
   and the scheduler does not activate while that hospital has paused automation.
2. "Skip next round" is used up only by a round that actually completed.
3. The federation policy can only make a run stricter, never looser.
4. Heartbeats accept older version ids such as `progression-v3`, so Site Agents report again.
5. A run is shown as finished only after all its follow-up steps are done. This fixed an
   intermittent test failure and stopped test runs writing into the real `data/` folder.
6. A lost or different signing key is reported ("Key unavailable") instead of being silently
   replaced, and revocations stay in force after a key change.

**Checks:** 193 tests pass, the timing test passed 10 out of 10 runs, and the frontend builds.

The architecture guide and this activity log were brought up to date afterwards.

---

## Open items

* **Site Agent data checks:**
  * one out-of-range value blocks a whole hospital;
  * a cohort that grows by more than 50% is blocked;
  * staging runs are checked with progression rules.
* **Scheduler:** show "activation refused" in the interface, so a model that stopped updating is
  visible.
* **Damaged files:** a damaged `revocations.json`, policy file or Site Agent baseline should fail
  cleanly.
* **Reports:** label pooled scores with the hospitals that took part, so rounds with different
  hospitals are not compared directly.
* **Other documents:** the project report, requirements status, gap analysis and security register
  do not yet cover the work of 4–5 October.

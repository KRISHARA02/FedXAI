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
| Partial | FR-01 (SCAFFOLD, FedAvg, FedProx; FedAvg is the default because the three tie on ADNI; no Flower, no FedNova), FR-20 (per-site metrics and fairness gap per run; no separate consortium dashboard), FR-23 (base model trained on ADNI baseline tables from 73 sites grouped into three nodes, not on separate hospital data), FR-24 (runs are started manually, not scheduled) |
| Not implemented | FR-14, FR-15 patient app and document OCR; FR-26 to FR-30 patient health assistant; FR-31 (version 2) |

## 5. System architecture

```text
 React UI (clinician / site administrator)
      |  HTTPS JSON, bearer session token
      v
 FastAPI node (app/backend)  ---------------------------------------------+
   routes: auth, overview, patients/visits/assessments, consortium,       |
           model-versions, audit                                          |
   services: clinical_service      consortium_service                     |
      |    (assessment on this node)     |  (training runs, background)   |
      v                                  v                                |
 SQLite node DB                  Aggregation server (app/ml/federated)        |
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
| `app/ml/data/cohort.py` | The 20 structured parameters of PRD 4.3 (units, ranges, required flags); synthetic three-site cohort with scanner bias, cognitive reserve, missing values and 24-month conversion labels; synthetic demo patients |
| `app/ml/data/adni.py` | Real ADNI baseline cohort from the ADNIMERGE2 tables: feature mapping (FreeSurfer 7 volumes, Fujirebio plasma p-tau217), 24-month conversion labels, FreeSurfer calibration, whole ADNI sites grouped into the three nodes |
| `app/ml/data/mri_regions.py` | Amygdala volume and cortical thickness of seven regions from FreeSurfer 7 (UCSFFSX7) |
| `app/ml/data/longitudinal.py` | Month-12 landmark cohort with change-over-time features (experiment; no gain) |
| `app/ml/data/preprocessing.py` | ICV adjustment; ComBat-style site harmonisation (age and sex effects kept); standardisation; missing-value flags; missing-data refusal. Fitted from per-site sums only |
| `app/ml/models/tabular_mlp.py` | One-hidden-layer MLP (32 units), no BatchNorm |
| `app/ml/federated/federation.py` | Site nodes, local training (FedAvg / FedProx / SCAFFOLD, optional DP-SGD), aggregation, per-site evaluation, fairness counts, local-only comparison, release gate |
| `app/ml/federated/egress.py` | Allow-list check of every payload before it leaves a site |
| `app/ml/federated/privacy.py` | `dp_sgd_epsilon`: Renyi-DP accountant for DP-SGD (plus the older update-noise functions) |
| `app/ml/explainability/shapley.py` | Shapley values by sampled feature orderings; ranking; plain-language summary |
| `app/ml/evaluation/clinical_metrics.py` | PR-AUC, recall at specificity 0.70, balanced accuracy, recall per education band and sex |
| `app/ml/evaluation/calibration.py` | Platt / temperature scaling fitted from site sums, the validation-chosen threshold, Brier score and calibration error |
| `app/ml/model_registry.py` | Artefact storage, hashing, signing, release status, activation, roll back, verified loading |
| `app/backend/core/` | Settings, SQLite schema, sessions and password hashing, audit chain, first-start seeding |
| `app/backend/services/clinical_service.py` | Patients, visits, assessment (inference + SHAP), feedback, report |
| `app/backend/services/consortium_service.py` | Sites overview, training runs in a background thread, run reports |
| `app/frontend/src/pages/` | Overview, Patients, PatientWorkspace (assessment screen), Training, Sites, ModelVersions, Reports |

**Earlier research track.** The 3D-MRI CNN, clinical/MRI fusion model, Grad-CAM and the FedAvg
coordinator with gRPC transport remain as Python modules (`app/ml/`) with their tests, for the
imaging work (Option B). Their REST endpoints and the email-OTP login were removed on 2026-10-03
because they were open without a login (security register SEC-01 to SEC-05).

## 7. Federated learning workflow

One training run (`run_federation` in `app/ml/federated/federation.py`). Each site splits its
labelled patients 65 / 15 / 20 % into training, validation and test (stratified). Training uses
only the first; calibration and the threshold only the second; every reported score only the
third.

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
4. **After the last round:** calibration (Platt scaling for progression, temperature scaling
   for staging) is fitted by Newton's method from each site's validation-loss gradient and
   Hessian, and the decision threshold is the lowest calibrated probability whose pooled
   validation specificity is at least 0.70, from per-threshold counts
   (`app/ml/evaluation/calibration.py`). Sites then score their test patients and report the metrics,
   recall and specificity at that threshold, calibration error, and true-positive counts per
   education band and sex; each site's epsilon is computed; each site also trains a model on its
   own data alone for comparison.
5. **Release gate:** the version is *released* only if every site's held-out score is within
   0.02 of the active version's score and every site's epsilon is at most 5 (NFR-05).
   Otherwise it is stored as *rejected* and cannot be activated.

Measured on the synthetic cohort (progression task, default settings, 10 seeds,
`python -m scripts.compare_aggregation --seeds 10 --first-seed 10`):

| | Consortium PR-AUC, DP-SGD (epsilon <= 4.89) | Consortium PR-AUC, no DP |
|---|---|---|
| FedAvg | 0.700 +/- 0.050 | 0.712 +/- 0.046 |
| FedProx | 0.700 +/- 0.049 | 0.712 +/- 0.046 |
| SCAFFOLD | 0.684 +/- 0.039 | 0.716 +/- 0.037 |

With DP, SCAFFOLD is slightly worse than FedAvg here (paired p = 0.010); without DP they tie.
This matches the PRD's own finding that site harmonisation removes most of the drift SCAFFOLD
corrects. Federation helps the smallest site (Hospital C) by +8 PR-AUC points over training alone
with DP and +3 without. These are synthetic-data numbers.

### Results on ADNI

Built with `python -m scripts.build_adni_cohort` from the ADNIMERGE2 tables (download of
2 Oct 2026): one baseline row per participant, 2,957 participants from 73 ADNI sites. Whole
ADNI sites are grouped into the three nodes (1,478 / 986 / 493 participants from 30 / 26 / 17
sites). Definitions are in `app/ml/data/adni.py`.

| ADNI phase | CN | MCI | AD | MCI converted by 24 m | MCI stable at 24 m | MCI, follow-up < 24 m |
|---|---|---|---|---|---|---|
| ADNI1 | 229 | 397 | 193 | 141 | 197 | 59 |
| ADNIGO | 1 | 128 | 0 | 7 | 104 | 17 |
| ADNI2 | 293 | 341 | 148 | 70 | 218 | 53 |
| ADNI3 | 378 | 242 | 73 | 18 | 146 | 78 |
| ADNI4 | 302 | 184 | 48 | 13 | 15 | 156 |
| **Total** | **1,203** | **1,292** | **462** | **249** | **680** | **363** |

The progression task uses the 929 MCI participants with a 24-month outcome (26.8 % converters,
so a random model has PR-AUC about 0.27). Missing at baseline: MoCA 29 % (scored from its items
where ADNI left the total empty), CSF 46 %, MRI volumes 18 %, plasma p-tau217 62 % (Fujirebio
Lumipulse; among the 929 labelled MCI participants 20 % have it). MRI volumes come from UCSF's
FreeSurfer 7 reprocessing of all phases (UCSFFSX7), which covers 91 % of labelled MCI
participants against 78 % with the older per-phase tables.

Each site splits its labelled patients 65 / 15 / 20 % into training, validation and test.
Default settings, 10 fresh seeds (10-19), test patients only (`python -m
scripts.compare_aggregation --data sites --seeds 10 --first-seed 10`). Brackets: gain over the
same node training alone, in points.

| Progression, PR-AUC | DP-SGD (epsilon <= 4.57) | Hospital A | Hospital B | Hospital C | No DP |
|---|---|---|---|---|---|
| **FedAvg (default)** | **0.694 +/- 0.052** | 0.686 (+2.3) | 0.690 (+10.6) | 0.725 (+13.5) | 0.727 +/- 0.057 |
| FedProx | 0.693 +/- 0.052 | 0.686 (+2.2) | 0.690 (+10.6) | 0.724 (+13.4) | 0.727 +/- 0.057 |
| SCAFFOLD | 0.691 +/- 0.072 | 0.689 (+2.6) | 0.676 (+9.1) | 0.732 (+14.2) | 0.721 +/- 0.062 |

At the threshold chosen on validation patients, FedAvg reaches recall 0.83 and specificity 0.69
on test patients with DP (0.85 / 0.68 without). Staging (CN / MCI / AD, FedAvg, 5 seeds):
balanced accuracy 0.799 +/- 0.020 with DP (epsilon <= 2.36).

Adding FreeSurfer 7 volumes and plasma p-tau217 did not change overall accuracy (paired over the
same 10 seeds: -0.007 PR-AUC with DP, p = 0.63; +0.001 without, p = 1.0). On the test patients
who have a plasma value (about 40 per split, 11 converters) PR-AUC rose from 0.62 to 0.65 with
DP and from 0.65 to 0.67 without, too few patients to call it a real gain.

**Amygdala volume and cortical thickness** (`app/ml/data/mri_regions.py`). The four volumes use a
small part of each FreeSurfer 7 run, which reports 326 regional measures. The model now also
takes amygdala volume (ICV-adjusted and harmonised like the other volumes) and the mean
left/right cortical thickness of seven regions Alzheimer's disease thins early: entorhinal,
parahippocampal, fusiform, inferior and middle temporal, precuneus and inferior parietal
(27 inputs, up from 19). They are measured for 96 % of labelled MCI participants. Paired test
(`python -m scripts.compare_mri_measures --seeds 10 --first-seed 10`, same patients, splits
and settings; test PR-AUC):

| | 19 inputs | + 8 MRI measures | Gain |
|---|---|---|---|
| No DP, seeds 10-19 | 0.727 | 0.760 | +0.034 (better in 8/10 seeds, p = 0.010) |
| DP, seeds 10-19 | 0.694 | 0.714 | +0.020 (7/10, p = 0.105) |
| DP, fresh seeds 20-29 | 0.685 | 0.712 | +0.027 (7/10, p = 0.064) |
| Logistic regression, 5-fold x 10 | 0.719 | 0.735 | +0.017 (better in 44/50 folds) |

With the measures built into the cohort, the default model reaches PR-AUC **0.719 +/- 0.057
with DP** (epsilon <= 4.57; recall / specificity at the threshold 0.84 / 0.68) and 0.759 +/-
0.063 without (0.88 / 0.69); the table above this paragraph is for the 19-input model. The
two-measure variant (AD-signature thickness composite plus amygdala) gave no clear gain. In the
SHAP check (3 seeds) all eight new measures push the estimate the expected way (thinner cortex,
smaller amygdala: higher risk), and inferior and middle temporal thickness are the two largest
contributions. Age now points slightly the other way (older: lower risk), as does RAVLT
forgetting: thickness is not age-adjusted, so for a given thickness an older patient's thinning
is more likely to be normal ageing. Staging (CN / MCI / AD) did not benefit: balanced accuracy
0.777 against 0.791 with the 19 inputs (paired, DP, seeds 10-19: -0.014, better in 3/10 seeds,
p = 0.23, not significant). Model versions store their input list; versions trained
before this change keep using their 19 inputs.

**Tried without gain.** Change since baseline (MMSE, ADAS-Cog 13, CDR-SB, FAQ, hippocampal and
ventricular volume, per year) on a month-12 landmark cohort (`app/ml/data/longitudinal.py`,
`scripts/compare_longitudinal.py`; 666 patients): +0.016 PR-AUC with DP (p = 0.28), -0.002
without. A yearly discrete-time survival model that also learns from 152 MCI patients followed
12-23 months: +0.001 (pooled logistic regression, p = 0.75). The learning curve is flat (594 to
743 training patients: +0.004), so more patients of the same kind help little; more informative
measurements do.

**How the defaults were chosen** (on the data before FreeSurfer 7 and plasma were added). `python -m scripts.tune_dp --data sites` tried 96
combinations of algorithm, batch size, learning rate and clip norm, then rounds and local
epochs for the best of them, each with the smallest noise that keeps every site's epsilon <= 5,
ranked by validation PR-AUC over 5 seeds. On 10 fresh seeds the chosen setting (FedAvg, learning
rate 0.05, clip 2.0) beat the earlier default (SCAFFOLD, 0.1, clip 1.0) by +0.013 PR-AUC (better
in 8 of 10 seeds, Wilcoxon p = 0.014) at the same noise 1.8 and epsilon 4.57, cutting the cost
of DP from 4.0 to 2.7 points. More rounds or local epochs did not help: under a fixed budget
they need more noise. FedAvg, FedProx and SCAFFOLD were indistinguishable on ADNI in every
paired comparison (p >= 0.25); FedAvg is the default because it is the simplest and sends the
least.

**Calibration.** With DP the raw probabilities were already close to observed rates. Without
DP the model overstated risk (mean estimate 40 % against 27 % observed; calibration error
0.138), and Platt scaling fitted on validation patients brought the error to 0.056.

**Explanations** (`python -m scripts.explain_global --data sites`, 5 seeds, 935 test patients):
the largest contributions come from ADAS-Cog 13, RAVLT immediate recall, FAQ, entorhinal volume
and APOE e4, and all 15 measurements with a clear effect, plasma p-tau217 included, push the
estimate in the direction the literature expects (for example a smaller hippocampus raises the
risk). Under DP the order of the measurements varies between training runs (mean rank
correlation 0.42; 0.77 without DP on the earlier data):
the leading factors are stable, the order of the minor ones is not. The check found and fixed
two problems: plasma p-tau217, then never measured, was blamed in every explanation because
the SHAP reference treated every test as measured; and MoCA pointed the wrong way while ADNI's
empty MoCA totals were ignored (now scored from the items: labelled MCI patients with a MoCA
went from 17 % to 62 %).

The education fairness gap cannot be judged on ADNI: participants are highly educated and the
"< 12 years" band holds about one converter per test split.

### MRI image model (ADNI + OASIS-2 + OASIS-1 raw scans, research scripts)

A separate, non-federated experiment: can CN / MCI / AD be read from the raw MRI scans alone?
Data, 529 patients:

* ADNI raw DICOM download: 2,338 series of every sequence type, 497 visits, 144 patients;
  labels from DXSUM, nearest exam date.
* OASIS-2 (longitudinal): 1,367 T1 scans, 373 visits, 150 patients.
* OASIS-1 (cross-sectional): 913 T1 scans, 235 patients with a CDR. Its 201 young controls
  (18-58, no CDR) and the 20 reliability rescans (no CDR on their rows) are left out.

OASIS labels: CDR 0 -> CN, 0.5 -> MCI, >= 1 -> AD. Patients are split once: 20 % per dataset held
out (105 patients, 215 visits; the ADNI test patients are the same in every run), the rest used
with 4-fold patient-level cross-validation.

**Trained model, in git:** `models/mri/` holds the model (`image_model.npz`, plain arrays, no
pickle), the template, brain mask and region atlas. Anyone with the repo can predict a visit and
check it against a known diagnosis:

```bash
python scripts/predict_mri.py path/to/dicom_folder_or_zip scan.nii.gz OAS1_0001_MR1_mpr-1_anon.hdr --labels truth.csv
```

`truth.csv` has columns `scan,diagnosis`; the script prints each prediction, marks it correct or
wrong, and gives accuracy and a confusion matrix. On the 215 held-out visits it gives the reported
prediction for 214 (registration uses a fixed seed; before that, 22 of 168 predictions changed
between runs). The exception is one of the 9 visits that contain a blank series (an empty
localizer): the script skips such series, training counted them as all-zero images. The scans themselves are not in git: the ADNI and OASIS data use agreements
do not allow sharing them, so each team member downloads them with their own account.

Pipeline (`scripts/train_adni_mri.py`, `scripts/final_adni_model.py`; run in WSL with CUDA torch,
SimpleITK and FastSurfer):

1. `prep` / `prep_oasis --release 2|1`: stream the zips / tar.gz files (never extracted), rebuild each series as
   a 3D volume in patient orientation, fit to an 80^3 cube, normalise intensity. Phase images are
   skipped in favour of magnitude where both exist; OASIS headers carry no usable orientation,
   so the axis order was chosen by registration score over all 16 options.
2. `register`: affine registration (Mattes mutual information, so FLAIR / T2 / field maps align
   too) to a study template built from the registered T1 scans; brain mask and ~100 regions from
   one FastSurfer run on the template.
3. Region features: mean intensity, dark (CSF) fraction, bright fraction and spread in the
   regions Alzheimer's disease affects first (hippocampus, amygdala, ventricles, entorhinal,
   parahippocampal and temporal cortex), z-scored within sequence family, averaged per visit.
4. Logistic regression per visit. If the ADNI tables zip is present, its FreeSurfer 7 volumes
   (UCSFFSX7) are stacked on top with gradient boosting.

Held-out patients (image model; full report with method and confusion matrices:
`docs/reports/MRI_Model_Accuracy_Report.pdf`). Balanced accuracy: chance = 0.33; brackets: 95 %
patient-level bootstrap interval.

| Held-out patients | Accuracy | Balanced accuracy | CN vs AD accuracy (AUC) |
|---|---|---|---|
| All (105 patients, 215 visits) | 0.423 | 0.426 | 0.671 (0.72) |
| ADNI (28 patients, 100 visits) | 0.270 | 0.284 (0.14-0.46) | 0.580 (0.63) |
| OASIS-2 (30 patients, 68 visits) | 0.588 | 0.588 (0.43-0.73) | 0.717 (0.83) |
| OASIS-1 (47 patients, 47 visits) | 0.511 | 0.473 (0.33-0.60) | 0.794 (0.82) |

The ADNI test score fell from 0.41 (before OASIS-1) to 0.28, but on the 114 ADNI development
patients the model trained on all three datasets scores 0.452, the same as before (0.425 trained
on ADNI alone). Three of the 28 ADNI test patients hold 40 of their 100 visits, so a few patients
move the test score a lot; its interval includes the earlier value.

What was tried, on the development patients only:

* A 3D CNN on raw volumes and then on registered volumes stayed at chance (balanced accuracy
  0.37-0.40); it could not fit even 200 registered brains, which look alike once aligned. A
  single dark-voxel fraction already beat it (0.415), so the CNN was dropped for region features.
* Adding ADNI FreeSurfer 7 volumes raised ADNI cross-validation to 0.55 balanced accuracy, but
  held-out ADNI patients reached only 0.36.
* Adding OASIS did not help ADNI (cross-validated balanced accuracy 0.425-0.463 trained on ADNI
  alone, 0.452 with both OASIS sets) but each dataset scores best when it is in the training data:
  trained on ADNI alone, OASIS-1 reaches 0.31; trained on all three, 0.46. A model trained on one
  study's scanners transfers poorly to another, which is the case for training at each site.

The images separate CN from AD reasonably; MCI is the weak class (structural change in MCI is
small, and OASIS CDR 0.5 mixes MCI with very mild dementia). Not usable for diagnosis.

### Single network: stage and 12/24-month risk in one model (task `unified`)

One neural network (`app/ml/models/unified_net.py`) answers both clinical questions in one pass from any subset
of the 27 inputs: CN / MCI / AD probabilities and the risk of dementia within 12 and 24 months (the 24-month
risk is never below the 12-month one). It replaces the separate progression and staging models: the monthly
cycle trains it, the release gate holds every hospital to both its stage balanced accuracy and its 24-month
risk PR-AUC, each head is calibrated on validation patients, and an assessment explains both answers (SHAP).
The clinician records measurements only; no progression risk is shown when Alzheimer's is the most likely stage.

On the same 590 held-out ADNI patients (scripts/compare_unified_federated.py,
docs/reports/Unified_Federated_vs_Centralised.md):

| training | stage accuracy | 24-month risk AUC (MCI) | privacy |
|---|---|---|---|
| centralised prototype (scripts/train_unified_model.py) | 0.868 | 0.886 | none |
| federated FedAvg | 0.880 | 0.888 | none |
| federated FedAvg + DP-SGD (width 64/32, noise 2.0, 30 rounds) | 0.697 | 0.811 | epsilon <= 4.0 every hospital |

The DP setting was chosen on the hospitals' validation patients among the settings with epsilon <= 5 at the
smallest hospital (256 training patients), which is what limits it. Later visits (`--longitudinal`,
`build_adni_cohort --with-later-visits`) add about 4,300 training rows: they leave the all-tests 24-month AUC
unchanged (0.888) and make the model more robust when tests are missing (stage balanced accuracy without MMSE
and CDR-SB 0.577 -> 0.668). DP-SGD protects each training row, so with several visits per patient the
per-patient guarantee is weaker (about epsilon times the patient's number of rows).

## 8. Explainable AI workflow

For an assessment (`clinical_service.run_assessment`):

1. The visit's values plus the patient's sex, education and age at the visit form the record.
2. Missing-data rules (FR-08): age, sex, education and MMSE are required; volumes need an ICV;
   if more than 50 % of the model's inputs (27 since amygdala volume and cortical thickness were
   added; 19 for earlier versions) are missing, the assessment is refused.
3. The record is ICV-adjusted, harmonised with this site's frozen parameters, standardised, and
   missing values are flagged.
4. The MLP's outputs go through the version's calibration, giving class probabilities that match
   observed rates on validation patients. For progression, `p(convert)` is compared with the
   version's decision threshold ("elevated" or "lower" risk). **Confidence** is the distance of
   the estimate from that threshold on a 0 to 1 scale; it is not itself a probability.
5. **SHAP:** each clinical feature is one player. Switching a feature off replaces its inputs
   with those of the reference patient, the consortium average: every value at the consortium
   mean and every missing-value flag at the consortium's missing rate, so a test that is never
   done gets no credit or blame. Shapley values are estimated from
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
| | Calibration sums (validation-loss gradient and Hessian for 1-2 parameters; per-threshold validation counts) |

What is real and what is simulated:

* **Egress guard (real, in code).** `app/ml/federated/egress.py` rejects any payload with unknown
  keys, strings, patient rows, arrays of an unexpected shape or non-finite values. Tests insert
  canary identifiers into all three cohorts and check that none appears in the recorded traffic.
* **DP-SGD (real).** Per-patient clipping and Gaussian noise. Epsilon comes from the Renyi-DP
  bound of the sampled Gaussian mechanism. The bound assumes Poisson sampling, while training uses
  shuffled fixed-size batches, the usual approximation. Default settings: noise 1.8, clip 2.0,
  batch 16, learning rate 0.05, 10 rounds; at delta = 1e-5 the largest site epsilon is 4.57 on
  ADNI and 4.89 on the synthetic cohort (progression). The release gate rejects any run above 5.
* **Model artefacts** contain weights, preprocessing statistics, the calibration, the threshold
  and the SHAP reference (zeros and the consortium's missing rates), with no patient rows. A test
  checks this.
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

**SQLite tables** (`app/backend/core/database.py`): `users`, `sessions` (token hash + expiry),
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
| GET | `/consortium/sites`, `/consortium/runs`, `/consortium/runs/{id}` | scoped by role | Sites (with Site Agent status) and runs |
| POST | `/consortium/sites/{id}/participation`, `/automation`, `/agent/check` | own hospital's administrator | Training participation, Site Agent automation, run checks |
| POST | `/consortium/runs`, `/consortium/runs/{id}/stop` | SUPER_ADMIN | Start / stop training |
| GET | `/model-versions`; POST `/model-versions/{id}/activate` | scoped / SUPER_ADMIN | Registry; activation request (validated) |
| POST | `/model-versions/rollback/{task}`, `/model-versions/{id}/revoke` (`{"reason": ...}`) | SUPER_ADMIN | Roll back / revoke (signed) |
| POST | `/federation/heartbeat` | Site Agent token | Operational status of a hospital's Site Agent |
| GET / PUT | `/federation/policy`; GET `/federation/public-key`, `/federation/revocations` | see docs | Policy (tighten-only), signing key, signed revocations |
| GET | `/reports/global`, `/reports/site`, `/reports/clinical` | by role | Role-scoped reports |
| GET | `/audit`, `/audit/verify` | SUPER_ADMIN (all) / HOSPITAL_ADMIN (own hospital) | Audit log and chain check |

Roles, hospital tenancy, the Site Agent, training participation, signing, rollback and revocation are
described in [docs/GOVERNANCE.md](docs/GOVERNANCE.md).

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
   Any earlier released version can be restored with *Restore*. If the active version fails in
   use, *Roll back* withdraws it (with a reason recorded in the audit log) and restores the version it
   replaced, after checking that version still loads and answers. The node does the same on its own
   when a version activated by the monthly scheduler fails its health check, or when the active
   artefact can no longer be loaded during an assessment. A withdrawn version is never restored
   automatically. Sites and Model versions are for site administrators only.
4. **Clinician signs in**, opens *Patients* and finds the patient in the **hospital records** (name or MRN;
   the patient is already registered at the hospital desk), then *Add to my log*. At each visit,
   *Import hospital results* creates today's visit from the hospital's current vitals, lab results, test
   scores and MRI measurements (each value shows its source and date) and runs the assessment. The clinician
   never records a diagnosis. Patients can still be registered and visits recorded by hand. The hospital system
   is a FHIR R4 server set with `FEDXAI_HOSPITAL_FHIR_URL` (`FEDXAI_HOSPITAL_FHIR_TOKEN` if it needs one);
   codes are mapped in `app/backend/services/hospital_service.py`. Without it, development uses a simulated
   hospital with synthetic patients. The patient's log warns when they get worse (stage moving towards
   dementia, 24-month risk up 10 points or more, MMSE down 3 or more points a year).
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
cd app/frontend && npm install && cd ../..
```

## 14. Running

```bash
# Backend (creates data/fedxai_node.db, the synthetic cohorts and the demo accounts on first start)
uvicorn backend.main:app --app-dir app --host 127.0.0.1 --port 8000

# Frontend (second terminal)
cd app/frontend && npm run dev      # http://localhost:5173
```

Sign in as `admin` (super administrator: federation, training, model lifecycle), `admin.a` / `admin.b`
(hospital administrators of hospitals A and B: Site Agent, participation, local reports) or `dr.rao`
(clinician at hospital A). The password is the value
of `FEDXAI_DEMO_PASSWORD` (default `fedxai-demo`) when the node first starts. To add accounts:
`python -m scripts.create_user <username> "<full name>" CLINICIAN|HOSPITAL_ADMIN|SUPER_ADMIN [--hospital hospital_a]`.

A new node has no active model. Train one as `admin` (about 10 seconds), activate it, then
assess patients as `dr.rao`.

**Real ADNI data (optional).** With ADNI access, download *ADNIMERGE2* (ARC Builder, Study
Files) and put `ADNIMERGE2.tar.gz` in `download/`, then:

```bash
pip install pyreadr
python scripts/extract_adnimerge.py download/ADNIMERGE2.tar.gz DXSUM REGISTRY PTDEMOG MMSE MOCA ADAS CDR FAQ NEUROBAT APOERES UPENNBIOMK_ROCHE_ELECSYS UCSFFSX UCSFFSX51 UCSFFSX6 UCSFFSX7 UPENN_PLASMA_FUJIREBIO_QUANTERIX
mkdir -p data/adni && unzip -o download/adni_tables.zip -d data/adni
python -m scripts.build_adni_cohort           # writes data/sites/<node>/records.csv
```

Restart the backend and train a new model; models trained on the synthetic cohort carry its
harmonisation parameters and should not be used on ADNI records. Delete `data/sites/` to go back
to the synthetic cohort. `data/adni/` and `data/sites/` are git-ignored: ADNI data must not be
committed or shared outside the ADNI data use agreement.

**MRI scans (imaging, step 1 of Option A).** In a patient's visit, *MRI scans → Upload scans* takes a
.zip of the visit's DICOM files. They are converted to NIfTI with dcm2niix; T1 (MP-RAGE), FLAIR,
T2-Star and PD/T2 series are kept, setup scans are dropped, and the raw DICOM is discarded. The
images stay on the node in `data/scans/visit_<id>/` (git-ignored) and can be scrolled in three
planes.

**Brain volumes from the T1 scan (step 2).** *Measure brain volumes* runs
[FastSurfer](https://github.com/Deep-MI/FastSurfer) on the visit's T1 scan (a few minutes on a GPU)
and shows the hippocampus, entorhinal cortex, ventricle, whole-brain and intracranial volumes next to
the visit's values; the clinician copies them in after checking. They are not yet calibrated to the
FreeSurfer releases the model was trained on, and intracranial volume is estimated from the brain
mask. FastSurfer runs on Linux; on Windows it runs inside WSL (no `sudo` needed, uses `uv`):

```bash
git clone --depth 1 --branch stable https://github.com/Deep-MI/FastSurfer.git ~/FastSurfer
uv venv --python 3.12 ~/fastsurfer-env && source ~/fastsurfer-env/bin/activate
cd ~/FastSurfer && uv pip compile --torch-backend=cu128 requirements.txt -o /tmp/fs.txt && uv pip sync --torch-backend=cu128 /tmp/fs.txt
```

Use `--torch-backend=cpu` without an NVIDIA GPU. Another setup can be used with
`FEDXAI_FASTSURFER_CMD` (default on Windows: `wsl -e bash -lc "source ~/fastsurfer-env/bin/activate && ~/FastSurfer/run_fastsurfer.sh {args}"`).

Other commands:

```bash
python -m scripts.compare_aggregation --seeds 10                  # FedAvg vs FedProx vs SCAFFOLD, paired, with DP
python -m scripts.compare_aggregation --seeds 10 --no-dp
python -m scripts.compare_aggregation --data sites --task staging # on the ADNI nodes
python -m scripts.tune_dp --data sites                            # DP settings within epsilon <= 5, ranked on validation
python -m scripts.explain_global --data sites                     # what drives the model; direction and stability
python scripts/generate_pdf.py                                    # docs/PROJECT_REPORT.md -> docs/FedXAI_Project_Report.pdf
```

## 15. Testing

```bash
python -m pytest -q                        # 129 tests, about 50 s on a laptop CPU (pytest.ini puts app/ on the path)
cd app/frontend && npx tsc --noEmit && npm run build
python -m scripts.ui_smoke_test            # browser walk-through; needs both servers and Playwright
```

The structured-feature pipeline is covered by these files:

| File | Covers |
|---|---|
| `test_cohort_preprocessing.py` | Reproducible cohort, conversion rate, ICV adjustment, harmonisation removes the site offset, missing-data rules |
| `test_egress_guard.py` | Allow-list accepts valid payloads and rejects nine kinds of leak, and calibration payloads that could carry more; canary identifiers never appear in recorded traffic |
| `test_federated_scaffold.py` | SCAFFOLD equals FedAvg in round 1 and differs after; sample-weighted aggregation; payload contents; vectorised per-patient gradients equal one backward pass per patient; accountant behaviour; release gate rejects non-DP models and compares against the active version |
| `test_calibration.py` | Calibration fitted from site sums equals pooled maximum likelihood (Platt and temperature); the threshold meets specificity 0.70 on pooled validation counts; Brier and calibration error; a run keeps training, validation and test apart and stores the calibration in the artefact |
| `test_governance.py` | Roles and hospital scoping, patient records only for the node's clinicians, Site Agent identity and heartbeat egress checks, automation pause, skip / pause / readiness-blocked participation, record-count confirmation, tighten-only policy, Ed25519 signatures, activation refused without the release gate or with a bad signature, signed revocation (forged ones ignored), scoped model views, reports and audit, request ids, database migration |
| `test_rollback.py` | Roll back restores the replaced version, skips versions that fail their health check, never restores a withdrawn one and withdraws the failed version even with nothing to restore; administrators only, reason required; the scheduler rolls back a version that fails after activation; an artefact that no longer loads is rolled back during an assessment |
| `test_shap_and_registry.py` | Shapley values match the closed form for a linear model, add up and are deterministic; a measurement nobody has gets no credit; activation and roll back; rejected versions cannot be activated; tampered or wrongly signed artefacts are refused; artefacts hold no patient data; two nodes give identical output |
| `test_adni_cohort.py` | ADNI builder on hand-made ADNI-shaped tables: 24-month labels, baseline matching and screening window, "not done" codes, Elecsys clipping, failed segmentations, FreeSurfer calibration, MoCA scored from items, whole sites per node |
| `test_clinical_api.py` | Sign-in required; role checks; full assessment workflow under 5 s; what-if stores nothing; missing-data refusal; range validation; no result without explanation; audit chain detects an edit |

The tests of the earlier research track's modules also still pass.

## 16. Known limitations

* **ADNI is one study, not three hospitals.** The ADNI results come from one protocol with
  central quality control, split by site; real hospitals differ more. Baseline features only;
  plasma p-tau217 is measured for only 20 % of labelled MCI participants; MoCA and CSF are often
  missing; most FreeSurfer 7 runs have no QC rating yet. FreeSurfer releases are put
  on one scale using cognitively normal participants of all nodes, a step done before the
  federation rather than inside it. The synthetic cohort remains the default for development.
* **One process.** The hospitals are simulated in-process; there is no Flower, gRPC or network
  boundary for the structured pipeline.
* The threshold and the calibration are fitted on 15 % of each site's patients (about 140 MCI
  patients in total on ADNI), so the specificity reached on new patients varies around the 0.70
  target (0.70 on average over 10 seeds, single runs from 0.59 to 0.76). Per-site test sets
  are small, so the reported calibration error is noisy.
* "Confidence" is a margin from the threshold, not a probability.
* Under DP, explanations vary between training runs (rank correlation 0.42 across seeds): the
  leading factors are stable, the order of the minor ones is not.
* The fairness gap is measured on small test groups (about 20 converters per education band) and
  is noisy.
* Harmonisation is location/scale only (no empirical-Bayes shrinkage); a site unknown to the
  model is not harmonised.
* SQLite without encryption at rest; no HTTPS configuration; no multi-factor login; accounts are
  created by script, and there is no account management screen.
* Open security issues are tracked in `docs/security/REGISTER.md` (`python -m scripts.security_check`).
* No FedNova, no secure aggregation.
* The MRI image model (section 7) is a standalone experiment, not part of the federation: affine
  registration at about 3 mm, 529 patients, and OASIS left-right orientation is ambiguous. Its
  3-class accuracy on held-out patients is 0.42 (CN vs AD 0.67); MCI is mostly missed.

## 17. Future work

In PRD order:

1. External validation of the tabular model on a second cohort (OASIS, or NACC). (Change-over-time
   features and a time-to-conversion model were tested on ADNI and gave no gain; see section 7.)
   The MRI image model already combines ADNI, OASIS-2 and OASIS-1 scans; next for it: full-resolution
   FastSurfer per T1 scan, and training it federated, one node per study.
2. Separate processes per site with Flower transport and per-site PostgreSQL (phases 0 and 5).
3. FedNova step normalisation, since the sites take 22, 16 and 7 local steps per epoch.
4. A packet-capture "nothing leaks" demonstration over a real network (phase 6).
5. Privacy-utility curve over epsilon in {1, 3, 5, inf} and a membership-inference check (phase 9).
6. Patient application: upload, OCR, confirmation, deletion, no risk figure (phase 8).
7. Health assistant with safety router and a self-hosted language model (phase 11).
8. Keycloak/OIDC with MFA, HTTPS, encryption at rest, scheduled rounds (phase 12).
9. Close the open items of the security register (HTTPS, encryption at rest, MFA).

## Project structure

```text
FedXAI/
├── README.md                      you are here
├── requirements.txt               Python dependencies
├── pytest.ini                     test settings (adds app/ to the import path)
├── .env.example                   environment variables
│
├── app/                           everything that runs: UI, API and ML engine
│   ├── frontend/                  React + Vite UI
│   │   └── src/
│   │       ├── pages/             Login, Overview, Patients, PatientWorkspace, Training, Sites, ModelVersions, Reports
│   │       ├── components/        ShapChart, LineChart, RunReport, ValuesForm, Common, format
│   │       ├── services/api.ts    typed API client and session storage
│   │       └── types/index.ts
│   ├── backend/                   FastAPI API (import as `backend`)
│   │   ├── main.py                app, middleware, routers, first-start seeding
│   │   ├── api/routes/            auth, overview, clinical, consortium, model_versions, audit_log
│   │   │                          + health
│   │   ├── services/              clinical_service, consortium_service, scan_service (MRI)
│   │   ├── core/                  config, database, sessions, audit, seed, security
│   │   └── schemas/               health response
│   └── ml/                        models and federated learning (import as `ml`)
│       ├── config/                config loader + default.yaml
│       ├── data/                  cohort.py, preprocessing.py + legacy MRI datasets
│       ├── models/                tabular_mlp.py + legacy MRI / clinical / fusion networks
│       ├── federated/             federation.py, egress.py, privacy.py + legacy coordinator and gRPC transport
│       ├── explainability/        shapley.py + legacy Grad-CAM / occlusion explainer
│       ├── evaluation/            clinical_metrics.py, calibration.py, metrics.py
│       └── model_registry.py
│
├── data/                          datasets and node runtime data (database, site records, registry, runs)
├── docs/                          ACTIVITY.md (work log), ARCHITECTURE.md, GOVERNANCE.md, PROJECT_REPORT.md (+ PDF), REQUIREMENTS.md, SRS_GAP_ANALYSIS.md
│   └── security/                  security register (REGISTER.md + PDF); check with python -m scripts.security_check
├── scripts/                       command-line tools: compare_aggregation, tune_dp, explain_global, build_adni_cohort,
│                                  create_user, ui_smoke_test, generate_pdf, verify_setup + legacy scripts;
│                                  MRI image model: train_adni_mri, final_adni_model, predict_mri, mri_* experiments,
│                                  xlsx_to_csv
├── models/mri/, models/pretrained/  trained MRI models + template, brain mask, atlas (in git)
├── tests/                         pytest suite
└── experiments/, logs/            generated outputs (git-ignored)
```

## Disclaimer

FedXAI is a clinical decision-support research prototype. It is not certified under CDSCO, FDA
or MDR and must not be used for clinical decisions. It does not diagnose and does not disclose
anything to a patient. Diagnosis, treatment and communication remain with the treating
clinician. Differential privacy gives a bounded, quantified guarantee, not anonymity.

## License

MIT

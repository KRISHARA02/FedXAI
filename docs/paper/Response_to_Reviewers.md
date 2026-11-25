# FedXAI: response to reviewers

**Where the numbers come from.** Real-data numbers come from the result files already in this
repository (`models/*/summary.json`, `docs/reports/*.md`). New analyses come from
`scripts/reviewer_analyses.py`, and their outputs are in `docs/reports/reviewer_analyses/*.json`.

ADNI participant data are covered by the ADNI data use agreement and are not in this repository, so the
new analyses ran on the **synthetic** three-hospital cohort (900 / 600 / 300 patients). They are labelled
as synthetic everywhere below. The same script runs unchanged on the three ADNI nodes once
`python -m scripts.build_adni_cohort` has built them:

```bash
python scripts/reviewer_analyses.py all --seeds 5
```

Changes to the manuscript are highlighted in yellow in `docs/paper/FedXAI_paper.tex`.

---

## Comment 1. Strengthen patient-independent and institution-independent validation using real clinical datasets

**Response.** All evaluations are already patient-independent. We now report every
institution-independent result we have on real data, and we add a leave-one-hospital-out test. That test
was run on the synthetic cohort here and will be repeated on ADNI. We do not claim external clinical
validation: the paper says the most important next step is validation at real hospitals.

**Patient independence (real data, already in the study).**
- *Clinical network (ADNI).* 590 patients are held out before training. They are never used for training,
  early stopping or thresholds. Each patient contributes one baseline row, so no patient appears in two
  splits.
- *MRI (ADNI, OASIS-1, OASIS-2).* Data are split by patient: 422 development and 105 test patients. A
  patient's visits are never split between training and test.
- *FreeSurfer models.* 558 ADNI and 45 OASIS-1 patients are held out and never used for training or
  model choice.

**Institution independence (real data, already in the study).**
- *ADNI nodes are built from whole acquisition sites:* 30, 26 and 17 of the 73 ADNI sites. No site is
  split across nodes, so between-site differences stay between hospitals.
- *MRI trained on one cohort and tested on another* (`docs/reports/MRI_Model_Accuracy_Report.md`,
  balanced accuracy, cross-validation):

  | trained on → scored on | ADNI | OASIS-2 | OASIS-1 |
  |---|---|---|---|
  | ADNI | 0.425 | 0.405 | 0.314 |
  | OASIS-2 | 0.420 | 0.452 | 0.485 |
  | OASIS-1 | 0.411 | 0.377 | 0.539 |
  | all three | 0.452 | 0.471 | 0.460 |

- *FreeSurfer, trained on ADNI and tested on OASIS-1 (CN vs AD).* AUC carries over (0.881 with or without
  site harmonisation). Accuracy does not: it is 0.437 without harmonisation and 0.937 with it. Ranking
  transfers across institutions, but the decision threshold has to be re-fitted at a new site.

**New: leave-one-hospital-out (synthetic, 5 seeds).** The federation trains on two hospitals and is
tested on the third. The third hospital's records are never seen and never harmonised (ICV adjustment
only). Each comparison is made on the same test patients as in the full three-hospital federation.

| left-out hospital | DP | stage bal. acc. (in fed. → unseen) | 24-month AUC (in fed. → unseen) |
|---|---|---|---|
| A (900) | no | 0.878 → 0.858 | 0.827 → 0.816 |
| B (600) | no | 0.904 → 0.891 | 0.836 → 0.811 |
| C (300) | no | 0.867 → 0.875 | 0.711 → 0.708 |
| A (900) | σ = 2.0 | 0.784 → 0.776 | 0.786 → 0.699 |
| B (600) | σ = 2.0 | 0.824 → **0.745** | 0.806 → 0.732 |
| C (300) | σ = 2.0 | 0.798 → 0.794 | 0.674 → 0.684 |

Without DP, an unseen hospital loses at most 0.02 balanced accuracy and 0.025 AUC. With DP, the
loss can reach 0.08 (hospital B). With 5 seeds, the smallest attainable Wilcoxon p is 0.0625, so none
of these differences can reach p < 0.05; we report them as effect sizes.

**Planned.**
1. Run `reviewer_analyses.py loho` on the three ADNI nodes, and leave-one-site-out over the 73 ADNI
   sites.
2. External validation on cohorts with different recruitment: AIBL, NACC and OASIS-3. The release
   gate's per-site checks already provide the test harness.
3. A prospective pilot at a partner hospital through the FHIR import. This needs ethics approval.

---

## Comment 2. Investigate the substantial degradation in disease-stage classification under differential privacy

**Response.** We investigated it on ADNI and with a controlled noise sweep. Four findings follow, and the
manuscript now states the cause of the loss correctly.

**(a) The loss is real and significant for stage accuracy (ADNI, Table II).**

| ADNI, all tests | FedAvg | FedAvg + DP (ε ≤ 3.97) | change |
|---|---|---|---|
| stage accuracy | 0.880 [0.851, 0.904] | 0.697 [0.659, 0.733] | −0.183, p < 10⁻¹³ |
| stage balanced accuracy | 0.882 | 0.748 | −0.134 |
| stage macro AUC | 0.976 | 0.875 | −0.101 |
| 24-month risk AUC (MCI) | 0.888 [0.823, 0.953] | 0.811 [0.731, 0.891] | −0.077, p ≈ 0.14 |

The intervals are Wilson intervals (accuracy) and Hanley–McNeil intervals (AUC), and the tests are
unpaired. The 24-month risk drop is **not** significant with 46 converters.

**(b) Much of the gap between "stage" and "risk" comes from the metric.** In AUC terms, the two outputs
lose a similar amount: 0.101 against 0.077 on ADNI. Stage accuracy uses the arg-max of three classes, and
the classes lie on a continuum (CN, MCI, AD). A small shift in the logits moves many MCI patients across a
boundary. The controlled sweep shows the same pattern (synthetic, 5 seeds):

| σ | ε | stage bal. acc. | stage AUC | 24-month AUC | 12-month AUC |
|---|---|---|---|---|---|
| no DP | ∞ | 0.885 | 0.970 | 0.808 | 0.950 |
| 0.5 | 131.7 | 0.840 | 0.966 | 0.803 | 0.940 |
| 1.0 | 13.9 | 0.834 | 0.960 | 0.801 | 0.933 |
| 1.5 | 7.1 | 0.813 | 0.947 | 0.791 | 0.921 |
| 2.0 | 4.8 | 0.800 | 0.932 | 0.771 | 0.896 |
| 3.0 | 2.9 | 0.744 | 0.885 | 0.633 | 0.773 |

At σ = 2.0, stage AUC falls by 0.038 (paired p = 0.0007) and 24-month AUC by 0.037 (p = 0.013), but
balanced accuracy falls by 0.085 (p = 0.002). Even the mildest noise (σ = 0.5) costs 0.045 balanced
accuracy while leaving AUC almost unchanged.

**(c) The cause is the noise-to-signal ratio of DP-SGD, not the smallest hospital.** The two-head network
has 5,765 parameters. With clip C = 2 and batch 16, the noise added to each averaged step has norm about
σC/|B|·√P ≈ 19 at σ = 2. The clipped gradient it is added to has norm at most 2, so the noise is roughly
ten times larger. Removing the smallest hospital lowers the largest ε from 4.77 to 3.19, but the accuracy
cost stays the same: 0.891 → 0.796 (−0.095) against 0.885 → 0.800 (−0.085) with all three hospitals.
**Manuscript change:** the Discussion said the DP cost "comes largely from the smallest hospital". It
now says only that the smallest hospital sets the reported ε.

**(d) DP mainly removes the advantage of the diagnosis-defining scores.** Without MMSE and CDR-SB, the DP
model's stage balanced accuracy is *higher* than the non-private federated model's: 0.653 against 0.521
(Table II). The non-private model gains most of its 0.882 from sharp cut-offs on MMSE and CDR-SB, which
ADNI itself uses to assign the diagnosis. DP noise prevents it from learning those cut-offs precisely. We
offer this as an interpretation, not a proven mechanism.

**Proposed next steps.**
- Fit per-class decision thresholds, not only temperature scaling, on pooled validation sums.
- Pretrain the trunk on public data, then fine-tune it with DP.
- Use larger effective batches through accumulation, which lowers the noise per step at the same ε.
- Use a smaller stage head.

---

## Comment 3. Improve MRI-based classification performance and investigate the reported balanced accuracy of 45.6%

**Response.** We investigated the 45.6% figure and report it as a negative result rather than tuning it on
the test set. Three-class CN/MCI/AD from a single structural MRI is a hard task, and our input pipeline
makes it harder. The same patients' scans, measured at full resolution by FreeSurfer, give much better
results. That is why the deployed platform passes FastSurfer measures to the clinical network rather
than using the CNN.

**Evidence for the causes (real data).**
1. *Mixed contrasts.* The ADNI download contains every sequence type (T1, FLAIR, T2\*, T2/PD, field maps),
   and the test scans are not all T1. The cohort with mixed sequences does worst. For the intensity
   model, held-out balanced accuracy is 0.284 on ADNI against 0.588 on OASIS-2 and 0.473 on OASIS-1, which
   are T1 only.
2. *Resolution.* Scans are affinely registered and cropped to 80³ voxels, about 3 mm. Hippocampal atrophy
   is a change of a few millimetres.
3. *Little data.* There are 422 development patients across three cohorts and scanners.
4. *Label noise.* OASIS CDR 0.5 mixes MCI with very mild AD. ADNI labels are the diagnosis nearest the
   scan date.
5. *MCI is the weak class.* Recall is 0.35 for CN, 0.47 for MCI and 0.55 for AD. The most common error is
   calling a CN visit MCI.
6. *Domain shift* between cohorts (see the table in Comment 1).

**Context.** The balanced accuracy of 0.456 is well above chance (0.333), and the AUC is 0.653. With
full-resolution FreeSurfer measures of the same disease, three-class balanced accuracy reaches 0.584
(accuracy 0.640 [0.599, 0.679], 558 patients). CN vs AD reaches 0.943 accuracy [0.912, 0.964] with an AUC of
0.958. Wen et al. (Med. Image Anal. 2020) also found that leakage-free 3D CNNs did no better than an SVM
on regional features.

**Planned improvements.**
- Use T1-weighted scans only.
- Use nonlinear registration at 1–1.5 mm.
- Train on ADNI's preprocessed MPRAGE plus OASIS-3.
- Report CN vs AD for the CNN.
- Federate the imaging model with DP. Cost: the ResNet has 14.4 M parameters, about 57.5 MB per
  transfer, against 23 kB for the clinical network (see Comment 6).

---

## Comment 4. Establish the reliability of SHAP and Grad-CAM explanations under varying privacy configurations

**Response.** We repeated the SHAP analysis at five noise levels, using the paper's binary model on the
synthetic sites cohort with 10 seeds and 64 antithetic orderings. Grad-CAM cannot be evaluated under
privacy yet, because the imaging model is trained centrally without DP. We say so explicitly.

**SHAP (synthetic, 10 seeds).**

| σ | ε | PR-AUC | between sites ρ | between runs ρ | single run vs no-DP consensus ρ | 5-run average vs other 5-run average ρ | top-5 overlap (single run) |
|---|---|---|---|---|---|---|---|
| no DP | ∞ | 0.683 | 0.925 | 0.524 | 0.696 | 0.904 | 0.62 |
| 0.8 | 17.1 | 0.674 | 0.926 | 0.386 | 0.607 | 0.736 | 0.54 |
| 1.2 | 8.1 | 0.669 | 0.926 | 0.336 | 0.542 | 0.640 | 0.52 |
| 1.8 | 4.3 | 0.655 | 0.924 | 0.201 | 0.359 | 0.502 | 0.48 |
| 3.0 | 2.3 | 0.610 | 0.913 | 0.142 | 0.155 | 0.455 | 0.36 |

**Findings.**
- *Agreement between sites does not depend on privacy* (ρ 0.91–0.93 at every σ). It measures how one
  model treats different hospitals' data, so DP noise does not reach it.
- *Reproducibility across training runs falls steadily as noise grows.* ρ drops from 0.52 to 0.14, and a
  single private model's ranking agrees poorly with the non-private consensus (ρ = 0.36 at ε ≈ 4.3).
  The paper's 0.506 / 0.233 values (5 seeds) are reproduced.
- *Averaging helps, and the top features survive.* Averaged over 10 runs, the top 5 are nearly the same
  set at every σ: APOE ε4, FAQ, sex, hippocampus and ventricles (CDR-SB instead of ventricles without DP).
  The long tail of small attributions is what reorders. We therefore recommend averaging over at least
  5–10 runs, or reporting only the top features, for any clinical reading of a private model's SHAP values.

**Grad-CAM.** Even without DP, the maps are only 1.8 times more likely than chance to fall in AD regions
(2.7% against 1.5%). They are consistent across cohorts (IoU 0.415). To test privacy, the ResNet would
need DP-SGD, with GroupNorm in place of BatchNorm, at several ε values, followed by the same IoU and
in-region analysis. This is listed as future work. We make no claim about Grad-CAM under privacy.

---

## Comment 5. Clearly distinguish real clinical dataset results from synthetic cohort experiments

**Response.** Done. Every result is now labelled in the manuscript (highlighted):

| result | data |
|---|---|
| Table II, two-head network, Section V-A/B, later visits | **real** ADNI (2,958 participants, 73 sites) |
| Table III, binary MCI→AD network | **real** ADNI (929 MCI participants) |
| Table IV, imaging (CNN, FreeSurfer) | **real** ADNI, OASIS-1, OASIS-2 |
| Grad-CAM localisation | **real** MRI |
| Table V, heterogeneity; aggregation comparison; five-epoch study | **synthetic** |
| Table VI, privacy-utility sweep | **synthetic** |
| SHAP stability | **synthetic** sites cohort |
| all new analyses in this response | **synthetic** (script ready for ADNI) |

Changes in the manuscript:
- The abstract's aggregation sentence now says "on a synthetic cohort".
- The section titles for heterogeneity/aggregation and privacy-utility say "(synthetic)".
- The captions of Tables II, IV and VI say "Real Data" or "Synthetic".
- The SHAP and Grad-CAM paragraphs open by naming their data.

---

## Comment 6. Provide comprehensive statistical significance, computational complexity and communication overhead analysis

### Statistical significance

- *Seeds.* The binary network, heterogeneity and five-epoch results are means over 10 seeds; the privacy
  sweep uses 5 seeds. Binary PR-AUC is 0.719 ± 0.057 with DP and 0.759 ± 0.063 without.
- *Paired tests* are already reported for the aggregation comparison (quantity skew −0.009, p = 0.13) and
  for adding the MRI thickness measures (+0.034, p = 0.010).
- *Approximate 95% confidence intervals for ADNI Table II* (590 held-out patients; 46 / 181 converters at
  24 months; 27 / 218 at 12 months):

  | | stage accuracy | 24-month AUC | 12-month AUC |
  |---|---|---|---|
  | central | 0.868 [0.838, 0.893] | 0.886 [0.821, 0.951] | 0.869 [0.781, 0.957] |
  | FedAvg | 0.880 [0.851, 0.904] | 0.888 [0.823, 0.953] | 0.850 [0.757, 0.943] |
  | FedAvg + DP | 0.697 [0.659, 0.733] | 0.811 [0.731, 0.891] | 0.778 [0.671, 0.885] |

  - Federated vs central is not significantly different: stage p = 0.53, 24-month AUC p = 0.97.
  - DP vs FedAvg is significant for stage accuracy (p < 10⁻¹³) but not for 24-month AUC (p ≈ 0.14).
  - The intervals are approximate (Wilson for accuracy, Hanley–McNeil for AUC, unpaired). Exact paired
    bootstrap and DeLong tests need the patient-level predictions. `compare_unified_federated.py` can save
    them, and we will report those tests in the revision.
- *DP sweep (synthetic)* uses paired t-tests over seeds (see Comment 2).

### Computational complexity

| component | parameters | cost per local step | measured (CPU, synthetic, per round, 3 hospitals) |
|---|---|---|---|
| two-head network, FedAvg | 5,765 | O(B·P) | 0.095 s |
| two-head network, FedAvg + DP-SGD | 5,765 | O(B·P) time and O(B·P) memory for per-example gradients | 0.245 s (2.6×) |
| binary MLP, FedAvg / + DP | 1,826 | O(B·P) | 0.016 s / 0.103 s |
| server aggregation | n/a | O(K·P) | negligible |
| harmonisation and calibration | n/a | O(n_k·d²) once per hospital, d = 27 | negligible |
| 3D ResNet-10 + tabular branch (central) | 14.4 M | about 2,500 times the clinical network | GPU, not federated |

A full 30-round DP federation of the two-head network takes about 10 s of wall time on one CPU. DP-SGD
is the dominant cost, and it is still small.

### Communication overhead (measured, synthetic, 3 hospitals)

| configuration | upload per round | download per round | total |
|---|---|---|---|
| two-head network, FedAvg, 30 rounds | 389 kB | 69 kB | 13.7 MB |
| two-head network, SCAFFOLD, 30 rounds | 778 kB | 138 kB | 27.5 MB |
| binary MLP, FedAvg, 10 rounds | 113 kB | 22 kB | 1.35 MB |
| binary MLP, SCAFFOLD, 10 rounds | 228 kB | 44 kB | 2.72 MB |

- The download is the model itself: 5,765 float32 values, about 23 kB per hospital.
- Each hospital uploads about 130 kB per round. The upload includes the JSON-encoded weights, the
  validation metrics and the harmonisation and calibration sums.
- Binary float32 encoding would cut the upload to about 23–30 kB.
- SCAFFOLD doubles traffic because it also sends the control variates, and it gives no accuracy gain here.
- DP adds no communication.
- A federated ResNet-10 would need about 57.5 MB per hospital per direction per round. That is the main
  reason the imaging model is not yet federated.

---

## Corrections made while checking the text against the results

| place | was | now | source |
|---|---|---|---|
| Table I, Section IV-B | federated two-head network, E = 1 | E = 1 with DP, **2 without DP** | `scripts/compare_unified_federated.py:107` |
| Aggregation paragraph | "within 0.01 of FedAvg, except under quantity skew…" | within 0.001, except quantity skew (0.009 lower, p = 0.13) and sites with DP (0.012 lower) | `docs/algorithms/FedXAI_Adaptive.md` §4.1, Table IV of the paper-tables script |
| Grad-CAM mask | hippocampus, amygdala, entorhinal, parahippocampal and temporal cortex | + inferior and middle temporal cortex and inferior lateral ventricles | `scripts/mri_gradcam_iou.py` (`AD_LABELS`) |
| Imaging model inputs | age, sex and 338 region features | + missing-age flag and sequence type | `scripts/train_adni_mri.py` (`tabular`) |
| Discussion | the DP cost to the stage output comes largely from the smallest hospital | the smallest hospital sets the reported ε | new analysis: removing it leaves the cost unchanged |
| Section V-A, Discussion | DP costs the stage output far more than the risk output | qualified: true for stage accuracy, but in AUC terms the losses are similar (−0.101 against −0.077) | Table II; Comment 2 (b) |

**Numbers in the text with no source in the repository** (marked `% CHECK` in the .tex):
- *The five-epoch aggregation results* (0.031, p = 0.06; 0.024, p = 0.01; 0.001; 0.011, p = 0.03).
  `docs/algorithms/FedXAI_Adaptive.md` still lists this run as in progress.
- *The μ = 1 and μ = 5 FedProx values* (0.679, 0.648).
- *ResNet per-class recall and "59 of 116".* These agree with the table's balanced accuracy and accuracy.
- *911 scans / 605 T1.*

Please confirm these from the original run logs, or rerun them, before resubmission.

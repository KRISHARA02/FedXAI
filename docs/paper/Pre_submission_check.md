# FedXAI revised paper (Final_research_1_1.pdf): pre-submission check

**What was checked.** Every number in the uploaded PDF was compared against:
- the results stored in this repository (`models/*/summary.json`, `docs/reports/`, `docs/algorithms/`);
- the repository's own privacy accountant (`app/ml/federated/privacy.py`), which recomputes ε;
- the class counts of the 590 held-out ADNI patients (240 CN, 258 MCI, 92 AD);
- the paper's own other numbers.

Most of the revision's new experiments are **not in any branch of the repository**: batch 64,
leave-node-out and leave-site-out, OASIS as a fourth client, the T1-crop ResNet-18, the SHAP σ sweep,
Grad-CAM randomisation, the timings and the DeLong/McNemar tests. For those, only internal consistency
could be checked.

Severity A items are factual or numerical errors a reviewer can find with a calculator or from the
previous version. Fix them before resubmitting. Severity B items are methodological or presentation
points a reviewer is likely to raise.

---

## A. Errors that can stop publication

### A1. The batch-64 privacy budget is impossible as stated (abstract, Table II, §V-B, Discussion)
- The paper reports batch 64, σ = 1.25, ε = 4.02, with noise σC/|B| = 0.039, under the same
  30 rounds × 1 epoch as the batch-16 run.
- The repository's accountant gives **ε = 17.5** for that setting (smallest node, 256 training
  patients, q = 64/256).
- ε ≈ 4 at batch 64 needs **σ ≈ 3.4**, which makes the noise per coordinate σC/|B| ≈ **0.106**, not 0.039.
- σ = 1.25 gives ε ≈ 4 only with about one round.

So either the run used a different number of rounds or epochs (then the comparison is not "a similar
budget"), or σ and ε are mismatched. This is the paper's headline fix, so it is the item most likely to
be checked.

| batch | σ | rounds | ε (accountant) |
|---|---|---|---|
| 16 | 2.0 | 30 | 3.97 ✔ (paper 3.97) |
| 64 | 1.25 | 30 | **17.54** (paper 4.02) |
| 64 | 3.5 | 30 | 4.34 |
| 64 | 1.25 | 1 | 3.98 |

### A2. The per-class recalls in §V-B cannot come from the 590 held-out patients
The paper reports MCI recall 81.3% → 48.6% and CN recall 92.4% → 85.1%. With 240 CN and 258 MCI
patients, none of these values can occur:

| reported | patients | nearest possible |
|---|---|---|
| CN 92.4% | 240 | 92.1% (221) or 92.5% (222) |
| MCI 81.3% | 258 | 81.0% (209) or 81.4% (210) |
| MCI 48.6% | 258 | 48.4% (125) or 48.8% (126) |
| CN 85.1% | 240 | 85.0% (204) or 85.4% (205) |

They are also inconsistent with Table I. With CN 92.5% and MCI 81.4%, the FedAvg accuracy of 0.880
needs AD recall 0.946, which makes balanced accuracy 0.895, not 0.882. If the recalls are averages over
seeds or nodes, say so. Otherwise recompute them on the 590 patients.

### A3. Table V's first row is not a ResNet
"ResNet-10, scratch: Bal. 0.426, Acc. 0.423, CN/AD AUC 0.715" is exactly the **logistic regression on
intensity features** (`docs/reports/MRI_Model_Accuracy_Report.md`: accuracy 0.423, balanced accuracy
0.426, CN vs AD AUC 0.715). The previous version labelled it "3D MRI, logistic". The repository also
records that the from-scratch CNN could not learn ("could not even memorise 200 registered brains",
`scripts/train_adni_mri.py`). Rename the row, or report a real from-scratch ResNet.

### A4. Cross-cohort imaging numbers are attributed to the wrong model, and one claim is false (§IV-C, §V-D)
- *Wrong model.* §IV-C says "the ResNet is trained on each cohort and tested on the others". §V-D then
  says "the imaging model … balanced accuracy 0.425 on ADNI, 0.405 on OASIS-2, 0.314 on OASIS-1 …
  CN vs AD AUC falls from 0.740 to 0.572". These are the **logistic intensity model's
  development cross-validation** values, not ResNet results and not held-out results.
- *False claim.* "Training on both cohorts gives the best result on every cohort (0.452 to 0.471)" is
  **false for OASIS-1**. OASIS-1 trained on itself scores 0.539, and OASIS-2 → OASIS-1 scores 0.485,
  both above 0.460. The pooled training also uses three cohorts, not "both".

### A5. Table VI (SHAP under privacy) mixes real and synthetic sources
- *Labelling.* The table is titled "Real ADNI". The repository's paper-tables script labels the same
  values (ρ 0.915 / 0.911 / 0.506 / 0.233) as **"SHAP: synthetic sites, 5 seeds"**
  (`scripts/render_paper_tables.py`). Rerunning the analysis on the synthetic cohort reproduces them
  closely (0.925 / 0.524 without DP; 0.201 between runs at σ = 1.8).
- *ε column.* It does not fit one setting. For the ADNI binary network, ε = 4.57 at σ = 1.8 implies
  ε ≈ **8.6** at σ = 1.2 and ≈ **3.0** at σ = 2.5, not 7.8 and 2.8. Note that 7.8 is the synthetic
  *severe* setting's ε at σ = 1.8.

Reviewer 1 explicitly asked to separate real from synthetic results, so this needs fixing. Rerun the
σ sweep on ADNI, or label the table "synthetic".

### A6. The "no DP" federated run used 2 local epochs, not 1 (Table I, Table II, §IV-B)
`scripts/compare_unified_federated.py:107` trains "federated FedAvg, no privacy noise" with
`local_epochs=2`. The DP runs use 1. The paper says all runs use "30 rounds of one local epoch".

This also confounds Table II. The drop from "No DP" (0.882) to "Clip only (σ = 0)" (0.841) mixes
clipping with halving the training. Either rerun no-DP with 1 epoch, or state the difference.

### A7. The unseen-site DP results use a different privacy level from the results they are compared with (§IV-C, Table III, §V-C)
- The two-head network's DP setting is σ = 2.0 (§III-C, Table I, ε 3.97). The leave-node-out and
  leave-site-out tests use **σ = 1.8** (ε 4.77 and 4.62).
- §V-C concludes that DP results on unseen sites (AUC 0.835 / 0.830) are "close to the site-mixed DP
  results (0.811)", in fact *higher*. Those runs had less noise.

Rerun Table III at σ = 2.0, or compare against a site-mixed run at σ = 1.8.

### A8. The ResNet-10 accuracy changed between versions
- The previous version reported accuracy 0.419. Its stated recalls (CN 0.35, MCI 0.47, AD 0.55 on
  116 / 66 / 33 visits) give exactly 0.419.
- Table V now gives **0.451** for the same model, with the same balanced accuracy of 0.456.

The reviewer has seen the earlier version. Use one value and make sure it is the right one.

### A9. The FreeSurfer SVM does not use 181 ROIs
The CN vs AD SVM is "svm_rbf on roi features" with **68** ROI features
(`docs/reports/ADNI_FreeSurfer_Accuracy_Report.md`). The 181 features belong to the three-class ensemble.

### A10. The bootstrap interval for the central 24-month AUC looks too narrow (§V-A)
- *The two intervals.* [0.852, 0.906] for central (width 0.054) and [0.836, 0.932] for FedAvg (width
  0.096), on the same 181 MCI patients with 46 converters.
- *Expected width.* The Hanley–McNeil standard error at AUC 0.886 is about 0.033, so a 95% interval
  should be about 0.12–0.13 wide.
- *Asymmetry.* The central interval is also lopsided (−0.034 / +0.020).

Check the bootstrap, for example whether it resampled patients or seeds.

### A11. The "no node C" ε needs checking (Table II, ε 3.12)
At σ = 2.0, ε = 3.12 means the smallest remaining node has about 400 training patients. The two-head
node sizes in the paper (about 0.8 × 986 → about 513 training patients for node B) give ε ≈ 2.8. This
may be right if the node sizes differ; verify it.

---

## B. Methodological and presentation points a reviewer is likely to raise

1. **The MRI ablation may be chosen on the test set.** Table V adds T1-only, the crop and ResNet-18
   step by step, scored on held-out patients. If those choices were made by looking at test results,
   that is the selection bias the paper itself cites (Wen et al.). State that each choice was fixed on
   validation or cross-validation. Also state whether rows are scored per scan (911 / 605) or per visit
   (215).
2. **The headline MRI model is not described in Methods.** §III-D describes only the ResNet-10 with a
   tabular MLP. The ResNet-18 on 96³ medial-temporal crops at about 1.2 mm needs a description:
   - where the crop is placed;
   - whether it is pretrained;
   - the augmentation and balanced sampling;
   - whether the tabular branch is kept;
   - how scans are combined per visit.
3. **OASIS labels are defined two ways.** §IV-A says CDR 0.5 is "impaired" and that OASIS has no MCI
   category. The three-class imaging results label OASIS CDR 0.5 as MCI
   (`MRI_Model_Accuracy_Report.md`). State the rule per experiment.
4. **The new results are not reproducible from the code base.** None of the experiments listed at the
   top exist in any repository branch. Neither do the five-epoch aggregation results or the μ = 1 / 5
   sweep: `docs/algorithms/FedXAI_Adaptive.md` still lists the five-epoch run as "in progress". If the
   venue asks for code or data availability, commit the scripts and their result files.
5. **Table VII is the theoretical weight size, not measured traffic.** 5,765 float32 values = 23.1 kB
   per message is correct. But the implementation sends JSON (weights + metrics + sums): measured about
   130 kB uploaded per hospital per round, 13.7 MB per 30-round run against the 4.15 MB in the table.
   Either call it "model payload", or report measured traffic.
6. **The paper has no adaptive *differential privacy*.** FedXAI-Adaptive adapts the FedProx strength μ,
   not the noise or clipping. The synthetic privacy sweep (−0.003 at ε = 4.9, −0.103 at ε = 4.1) was run
   with FedXAI-Adaptive, but §V-H does not say so. No balanced accuracy is reported for any aggregation
   algorithm under DP. See section C below for that measurement.
7. **2,958 vs 2,957 participants.** The two-head cohort has 2,958 and the binary nodes have 2,957.
   Explain the one participant.
8. **Hardware and timing.**
   - "NVIDIA GeForce RTX GPU" needs a model.
   - "1.18 s per hospital, about 2.8 times a plain round (SCAFFOLD: 0.49 s)" is unclear. 1.18 / 2.8 =
     0.42 s, so what is 0.49 s?
9. **Leftovers from the previous check that are still in this version.**
   - The Grad-CAM mask is listed as "hippocampus, amygdala, entorhinal, parahippocampal and temporal
     cortex". The code also uses inferior and middle temporal cortex and the inferior lateral
     ventricles.
   - The imaging MLP inputs also include a missing-age flag and the scan's sequence type.
10. **Faithfulness sign.** The table shows −0.242 → −0.134, but the text says "from 0.242 to 0.134".
11. **Remove the yellow highlighting** from the clean submission copy. Keep it only in the
    marked-up revision, if the venue asks for one.
12. **Relevance was rated "slightly relevant".** Content changes cannot fix that alone. If you resubmit
    to the same venue, open the abstract and introduction with the venue's theme, for example
    trustworthy, privacy-preserving or federated AI. Add a short comparison with prior federated AD work
    (FedVC-ADDiM, Jahan et al.) on comparable tasks, to show significance.

---

## C. Balanced-accuracy audit

✔ = matches the repository · ⚠ = inconsistent (see above) · ? = not in the repository, cannot verify

**Two-head network, 590 held-out ADNI patients (Table I)**

| setting | central | FedAvg, no DP | FedAvg + DP (ε ≤ 3.97) |
|---|---|---|---|
| all tests | 0.875 ✔ | 0.882 ✔ (but trained with E = 2, A6) | 0.748 ✔ |
| without MMSE / CDR-SB | 0.577 ✔ | 0.521 ✔ | 0.653 ✔ |
| MRI + demographics | 0.576 ✔ | 0.590 ✔ | 0.532 ✔ |
| 24-month risk bal. acc., all tests | 0.823 ✔ | 0.815 ✔ | 0.746 ✔ |

**Table II, DP mechanism**

| row | balanced accuracy | status |
|---|---|---|
| No DP | 0.882 | ✔ |
| Clip only | 0.841 | ? (confounded, A6) |
| DP, batch 16 | 0.748 | ✔ |
| DP, batch 64 | 0.816 | ? (ε impossible, A1) |
| DP, no node C | 0.789 | ? (ε to verify, A11) |

**Table III, unseen sites:** 0.774, 0.778, 0.737, 0.732. ? (σ = 1.8 vs 2.0, A7)

**Table IV, OASIS**

| row | balanced accuracy | status |
|---|---|---|
| regional, raw, CN vs AD | 0.633 | ✔ |
| regional, site CN, CN vs AD | 0.800 | ✔ |
| regional, CN vs impaired | 0.719 | ✔ |
| four-client two-head rows | 0.812 / 0.728 / 0.765 / 0.684 | ? |

**Table V, imaging**

| row | balanced accuracy | status |
|---|---|---|
| "ResNet-10, scratch" | 0.426 | ⚠ logistic regression (A3) |
| ResNet-10, MedicalNet | 0.456 | ✔ (accuracy 0.451 ⚠, A8) |
| T1 / crop / ResNet-18 | 0.548 / 0.612 / 0.654 | ? |
| FreeSurfer ensemble | 0.584 | ✔ |

**Binary MCI→AD network on ADNI:** FedAvg + DP balanced accuracy 0.760 (sens. 0.84 / spec. 0.68) ✔;
no DP 0.785 ✔; 19 inputs + DP 0.760 ✔.

**New: aggregation algorithms with and without DP (two-head network, synthetic sites cohort, 5 seeds,
30 rounds; DP σ = 2.0, ε = 4.77).** The paper reports no balanced accuracy for these, so this is a
new measurement, not a check (`docs/reports/reviewer_analyses/algorithms_dp_unified.json`).

| algorithm | stage bal. acc., no DP | stage bal. acc., DP | change vs FedAvg under DP | stage AUC, DP | 24-month AUC, DP |
|---|---|---|---|---|---|
| FedAvg | 0.885 | 0.800 | n/a | 0.932 | 0.771 |
| FedProx (μ = 0.01) | 0.884 | 0.799 | −0.001 (p = 0.22) | 0.932 | 0.772 |
| SCAFFOLD | 0.873 | 0.753 | **−0.047 (p = 0.015)** | 0.887 | 0.715 |
| FedXAI-Adaptive | 0.876 | 0.754 | **−0.046 (p = 0.010)** | 0.888 | 0.715 |

Under DP, SCAFFOLD and FedXAI-Adaptive are significantly worse than FedAvg. Both rely on SCAFFOLD's
control variates, which are built from noisy DP gradients. Without DP the gap is small (−0.012 and
−0.008). This supports the paper's choice of FedAvg. It is also a point a reviewer may raise if the
adaptive variant is presented as a contribution: it should not be recommended for DP training.

---

## D. Verified and correct

- **Table I, all 54 values.**
- **Abstract numbers:** 0.888 / 0.886, 88.0% → 69.7%, ε 3.97, OASIS AUC 0.881.
- **ε values:**
  - 3.97 for the two-head network at σ = 2.0 (recomputed);
  - 4.57 for the binary network;
  - 4.77 and 4.62 at σ = 1.8 are consistent with about 245–260 training patients.
- **Noise values:** σC/|B| = 0.25 at batch 16, σ = 2.0.
- **Dataset numbers:**
  - 2,958 participants (CN 1,203 / MCI 1,292 / AD 463);
  - 929 MCI, 26.8% converters;
  - 30 / 26 / 17 sites;
  - 590 / 2,368;
  - 1,478 / 986 / 493;
  - 256 training patients at the smallest node;
  - 181 MCI patients with 46 converters;
  - 2,793 ADNI / 226 OASIS-1;
  - 422 / 105 imaging patients.
- **Text values:** 63.2%, 0.897, 0.778 → 0.569, 4,300 later-visit rows.
- **Binary network:** PR-AUC 0.759 / 0.719, 2.7 × 0.268, FedProx 0.693, SCAFFOLD 0.691, FedAvg 0.694.
- **OASIS regional rows of Table IV.**
- **FreeSurfer ensemble** 0.584 / 0.640 and **SVM AUC** 0.958 / accuracy 0.943.
- **Grad-CAM** 2.7% vs 1.5%, IoU 0.415.
- **Table VII arithmetic:** 23.1 kB, 4.15 MB, 46.2 kB, 8.31 MB, 7.3 kB, 0.44 MB.
- **Synthetic heterogeneity numbers:** 0.012 / 0.028 / 0.047 / 0.091, 0.758 → 0.667, AUROC 0.845 →
  0.812–0.835, −0.003 at ε 4.9, −0.103 at ε 4.1, ημ = 0.05%.
- **Table V step differences:** 0.092 / 0.064 / 0.042 (arithmetic only).

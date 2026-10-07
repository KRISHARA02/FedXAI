# FedXAI MRI image model: accuracy report

Generated 2026-10-06 by `scripts/final_adni_model.py`. Research prototype, not for diagnosis.

## What the model does

Predicts CN (cognitively normal), MCI (mild cognitive impairment) or AD (Alzheimer's dementia) for one patient visit from its MRI scans alone. Every scan of the visit is rebuilt as a 3D volume, affinely registered to a study template, skull-stripped with a FastSurfer brain mask, and measured in the brain regions Alzheimer's disease affects first (hippocampus, amygdala, ventricles, entorhinal, parahippocampal and temporal cortex): mean intensity, dark (CSF) fraction, bright fraction and spread. A logistic regression on the visit's averaged measurements gives the class probabilities. Final model: image model only (ADNI Tables zip not present).

## Data

| Dataset | Scans | Labels | Development | Held out (test) |
|---|---|---|---|---|
| ADNI | raw DICOM, every sequence type | ADNI diagnosis nearest the scan date | 114 patients / 395 visits | 28 patients / 100 visits |
| OASIS-2 | T1 MPRAGE, longitudinal | CDR 0 = CN, 0.5 = MCI, >= 1 = AD | 120 patients / 305 visits | 30 patients / 68 visits |
| OASIS-1 | T1 MPRAGE, cross-sectional (+ rescans) | CDR 0 = CN, 0.5 = MCI, >= 1 = AD; no-CDR young controls excluded | 188 patients / 188 visits | 47 patients / 47 visits |

Patients are split once per dataset: 20 % held out and used only for the final scores below; the rest are used with 4-fold patient-level cross-validation. A patient's visits are never split between training and test.

Metrics: accuracy over visits; balanced accuracy = mean recall of the three classes (chance = 0.33); AUC = macro one-vs-rest; "CN vs AD" leaves MCI visits out.

- development: ADNI 114 patients, 395 visits, 1847 scans
- development: OASIS-2 120 patients, 305 visits, 1116 scans
- development: OASIS-1 188 patients, 188 visits, 733 scans

## Cross-validation on development patients (per visit, image model)

| trained on | scored on | result |
|---|---|---|
| ADNI | ADNI | accuracy 0.413, balanced accuracy 0.425, AUC 0.595 | CN vs AD: accuracy 0.692, AUC 0.740 |
| ADNI | OASIS-2 | accuracy 0.328, balanced accuracy 0.405, AUC 0.666 | CN vs AD: accuracy 0.412, AUC 0.699 |
| ADNI | OASIS-1 | accuracy 0.277, balanced accuracy 0.314, AUC 0.531 | CN vs AD: accuracy 0.427, AUC 0.572 |
| OASIS-2 | ADNI | accuracy 0.433, balanced accuracy 0.420, AUC 0.593 | CN vs AD: accuracy 0.706, AUC 0.694 |
| OASIS-2 | OASIS-2 | accuracy 0.518, balanced accuracy 0.452, AUC 0.654 | CN vs AD: accuracy 0.784, AUC 0.761 |
| OASIS-2 | OASIS-1 | accuracy 0.516, balanced accuracy 0.485, AUC 0.662 | CN vs AD: accuracy 0.733, AUC 0.769 |
| OASIS-1 | ADNI | accuracy 0.357, balanced accuracy 0.411, AUC 0.574 | CN vs AD: accuracy 0.659, AUC 0.680 |
| OASIS-1 | OASIS-2 | accuracy 0.200, balanced accuracy 0.377, AUC 0.621 | CN vs AD: accuracy 0.304, AUC 0.770 |
| OASIS-1 | OASIS-1 | accuracy 0.559, balanced accuracy 0.539, AUC 0.730 | CN vs AD: accuracy 0.748, AUC 0.819 |
| ADNI + OASIS-2 + OASIS-1 | ADNI | accuracy 0.453, balanced accuracy 0.452, AUC 0.608 | CN vs AD: accuracy 0.711, AUC 0.754 |
| ADNI + OASIS-2 + OASIS-1 | OASIS-2 | accuracy 0.557, balanced accuracy 0.471, AUC 0.698 | CN vs AD: accuracy 0.779, AUC 0.801 |
| ADNI + OASIS-2 + OASIS-1 | OASIS-1 | accuracy 0.553, balanced accuracy 0.460, AUC 0.693 | CN vs AD: accuracy 0.756, AUC 0.758 |

## Held-out patients (never used for training or choices): image model only (ADNI Tables zip not present)

### All datasets: 105 patients, 215 sessions

- accuracy 0.423, balanced accuracy 0.426, AUC 0.599 | CN vs AD: accuracy 0.671, AUC 0.715
```
              precision    recall  f1-score   support

          CN      0.632     0.474     0.542       116
         MCI      0.297     0.288     0.292        66
          AD      0.266     0.515     0.351        33

    accuracy                          0.423       215
   macro avg      0.398     0.426     0.395       215
weighted avg      0.473     0.423     0.436       215

confusion (rows = true CN/MCI/AD, cols = predicted)
[[55 35 26]
 [26 19 21]
 [ 6 10 17]]
```
### ADNI: 28 patients, 100 sessions

- accuracy 0.270, balanced accuracy 0.284, AUC 0.537 | CN vs AD: accuracy 0.580, AUC 0.626
```
              precision    recall  f1-score   support

          CN      0.438     0.259     0.326        54
         MCI      0.186     0.258     0.216        31
          AD      0.200     0.333     0.250        15

    accuracy                          0.270       100
   macro avg      0.275     0.284     0.264       100
weighted avg      0.324     0.270     0.280       100

confusion (rows = true CN/MCI/AD, cols = predicted)
[[14 30 10]
 [13  8 10]
 [ 5  5  5]]
```
### OASIS-2: 30 patients, 68 sessions

- accuracy 0.588, balanced accuracy 0.588, AUC 0.732 | CN vs AD: accuracy 0.717, AUC 0.834
```
              precision    recall  f1-score   support

          CN      0.733     0.629     0.677        35
         MCI      0.647     0.500     0.564        22
          AD      0.333     0.636     0.438        11

    accuracy                          0.588        68
   macro avg      0.571     0.588     0.560        68
weighted avg      0.641     0.588     0.602        68

confusion (rows = true CN/MCI/AD, cols = predicted)
[[22  3 10]
 [ 7 11  4]
 [ 1  3  7]]
```
### OASIS-1: 47 patients, 47 sessions

- accuracy 0.511, balanced accuracy 0.473, AUC 0.673 | CN vs AD: accuracy 0.794, AUC 0.815
```
              precision    recall  f1-score   support

          CN      0.760     0.704     0.731        27
         MCI      0.000     0.000     0.000        13
          AD      0.278     0.714     0.400         7

    accuracy                          0.511        47
   macro avg      0.346     0.473     0.377        47
weighted avg      0.478     0.511     0.479        47

confusion (rows = true CN/MCI/AD, cols = predicted)
[[19  2  6]
 [ 6  0  7]
 [ 0  2  5]]
```

## Limitations

- MCI is the weak class: its structural changes are small, and OASIS CDR 0.5 mixes MCI with very mild Alzheimer's dementia.
- Registration is affine at about 3 mm per voxel; full-resolution segmentation per scan would measure the hippocampus better.
- Each dataset comes from its own scanners; a model transfers poorly to a site it has not seen (see the cross-validation table), which is the case for federated training at each hospital.
- OASIS left-right orientation is ambiguous (its headers carry none).

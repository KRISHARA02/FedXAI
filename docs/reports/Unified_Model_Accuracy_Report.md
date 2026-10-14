# Unified FedXAI model v1.10: accuracy report

Trained 2026-10-12 on real ADNI (ADNIMERGE2). 2958 patients at their baseline visit (CN 1203, MCI 1292, AD 463); 27 input features, any of which may be missing. Held-out: 590 patients never used for training, early stopping or thresholds. Conversion labels: dementia diagnosed at any visit up to month 12 / 24; patients with shorter follow-up and no conversion are left out of that output.

- 12-month label known for 1118 MCI patients (134 converted) and 981 CN (0 converted)
- 24-month label known for 941 MCI patients (252 converted) and 802 CN (3 converted)

## Held-out patients, all tests

| model | stage accuracy | stage balanced acc | stage AUC | MCI 12-month risk AUC | MCI 24-month risk AUC | MCI 24-month balanced acc |
|---|---|---|---|---|---|---|
| **single network, 5-seed ensemble** | 0.868 | 0.875 | 0.973 | 0.869 | 0.886 | 0.823 |
| single network, one seed (mean ± sd of 5) | 0.863 ± 0.010 | | | | 0.885 ± 0.004 | |
| two separate networks (today's platform design) | 0.883 | 0.891 | 0.978 | 0.863 | 0.896 | 0.832 |
| logistic regression (three separate models) | 0.886 | 0.871 | 0.977 | 0.851 | 0.897 | 0.806 |

Single network, stage confusion (rows = true CN/MCI/AD, cols = predicted):
```
[[227  13   0]
 [ 26 203  29]
 [  0  10  82]]
```

## Held-out patients, without MMSE and CDR-SB (they define the ADNI diagnosis)

| model | stage accuracy | stage balanced acc | stage AUC | MCI 12-month risk AUC | MCI 24-month risk AUC | MCI 24-month balanced acc |
|---|---|---|---|---|---|---|
| **single network, 5-seed ensemble** | 0.632 | 0.577 | 0.879 | 0.850 | 0.897 | 0.824 |
| single network, one seed (mean ± sd of 5) | 0.627 ± 0.044 | | | | 0.896 ± 0.004 | |
| two separate networks (today's platform design) | 0.547 | 0.456 | 0.856 | 0.854 | 0.904 | 0.749 |
| logistic regression (three separate models) | 0.644 | 0.549 | 0.891 | 0.836 | 0.900 | 0.789 |

Single network, stage confusion (rows = true CN/MCI/AD, cols = predicted):
```
[[ 90 150   0]
 [  8 246   4]
 [  0  55  37]]
```

## Held-out patients, MRI + demographics only

| model | stage accuracy | stage balanced acc | stage AUC | MCI 12-month risk AUC | MCI 24-month risk AUC | MCI 24-month balanced acc |
|---|---|---|---|---|---|---|
| **single network, 5-seed ensemble** | 0.517 | 0.576 | 0.738 | 0.742 | 0.785 | 0.726 |
| single network, one seed (mean ± sd of 5) | 0.509 ± 0.014 | | | | 0.781 ± 0.017 | |
| two separate networks (today's platform design) | 0.553 | 0.587 | 0.764 | 0.748 | 0.792 | 0.727 |
| logistic regression (three separate models) | 0.434 | 0.334 | 0.617 | 0.691 | 0.784 | 0.722 |

Single network, stage confusion (rows = true CN/MCI/AD, cols = predicted):
```
[[120 103  17]
 [ 60 112  86]
 [  4  15  73]]
```

## Notes

- One model file (models/unified/unified_model.pt: five copies of the same network averaged) answers both questions in one pass; weights load with torch.load(weights_only=True), no pickle.
- The 24-month threshold is chosen on the early-stopping patients (Youden), never on the held-out ones.
- ADNI's diagnosis is made with MMSE and CDR among other criteria, so stage accuracy with those tests is partly circular; the 'without MMSE and CDR-SB' and 'MRI + demographics only' tables are the honest measure of what the model adds.
- Centralised prototype; the federated version trains the same network with FedAvg and DP-SGD.
- ADNI participant data stays under the ADNI data use agreement; only aggregate results and weights are in this repository. Research prototype, not for diagnosis.

# Unified FedXAI model v1.10: accuracy report

Trained 2026-10-15 on real ADNI (ADNIMERGE2). 2958 patients at their baseline visit (CN 1203, MCI 1292, AD 463); 27 input features, any of which may be missing. Held-out: 590 patients never used for training, early stopping or thresholds. Conversion labels: dementia diagnosed at any visit up to month 12 / 24; patients with shorter follow-up and no conversion are left out of that output.

- 12-month label known for 1118 MCI patients (134 converted) and 981 CN (0 converted)
- 24-month label known for 941 MCI patients (252 converted) and 802 CN (3 converted)
- later visits: 4299 extra training rows from 1607 training patients; 24-month label known for 1150 of them (246 converted)

## Held-out patients, all tests

| model | stage accuracy | stage balanced acc | stage AUC | MCI 12-month risk AUC | MCI 24-month risk AUC | MCI 24-month balanced acc |
|---|---|---|---|---|---|---|
| **single network, 5-seed ensemble** | 0.863 | 0.875 | 0.974 | 0.869 | 0.888 | 0.808 |
| single network, one seed (mean ± sd of 5) | 0.862 ± 0.005 | | | | 0.886 ± 0.006 | |
| two separate networks (today's platform design) | 0.880 | 0.875 | 0.976 | 0.871 | 0.894 | 0.831 |
| logistic regression (three separate models) | 0.903 | 0.870 | 0.977 | 0.851 | 0.882 | 0.812 |

Single network, stage confusion (rows = true CN/MCI/AD, cols = predicted):
```
[[227  13   0]
 [ 31 198  29]
 [  0   8  84]]
```

## Held-out patients, without MMSE and CDR-SB (they define the ADNI diagnosis)

| model | stage accuracy | stage balanced acc | stage AUC | MCI 12-month risk AUC | MCI 24-month risk AUC | MCI 24-month balanced acc |
|---|---|---|---|---|---|---|
| **single network, 5-seed ensemble** | 0.651 | 0.668 | 0.872 | 0.855 | 0.897 | 0.817 |
| single network, one seed (mean ± sd of 5) | 0.642 ± 0.040 | | | | 0.897 ± 0.008 | |
| two separate networks (today's platform design) | 0.658 | 0.643 | 0.868 | 0.858 | 0.899 | 0.814 |
| logistic regression (three separate models) | 0.749 | 0.726 | 0.882 | 0.832 | 0.883 | 0.792 |

Single network, stage confusion (rows = true CN/MCI/AD, cols = predicted):
```
[[ 93 147   0]
 [ 11 221  26]
 [  0  22  70]]
```

## Held-out patients, MRI + demographics only

| model | stage accuracy | stage balanced acc | stage AUC | MCI 12-month risk AUC | MCI 24-month risk AUC | MCI 24-month balanced acc |
|---|---|---|---|---|---|---|
| **single network, 5-seed ensemble** | 0.544 | 0.611 | 0.744 | 0.758 | 0.795 | 0.719 |
| single network, one seed (mean ± sd of 5) | 0.502 ± 0.056 | | | | 0.790 ± 0.008 | |
| two separate networks (today's platform design) | 0.564 | 0.609 | 0.759 | 0.760 | 0.787 | 0.701 |
| logistic regression (three separate models) | 0.407 | 0.333 | 0.514 | 0.689 | 0.729 | 0.643 |

Single network, stage confusion (rows = true CN/MCI/AD, cols = predicted):
```
[[147  73  20]
 [ 73  96  89]
 [  5   9  78]]
```

## Notes

- One model file (models/unified/unified_model.pt: five copies of the same network averaged) answers both questions in one pass; weights load with torch.load(weights_only=True), no pickle.
- The 24-month threshold is chosen on the early-stopping patients (Youden), never on the held-out ones.
- ADNI's diagnosis is made with MMSE and CDR among other criteria, so stage accuracy with those tests is partly circular; the 'without MMSE and CDR-SB' and 'MRI + demographics only' tables are the honest measure of what the model adds.
- Centralised prototype; the federated version trains the same network with FedAvg and DP-SGD.
- ADNI participant data stays under the ADNI data use agreement; only aggregate results and weights are in this repository. Research prototype, not for diagnosis.

# Unified network: federated (+ later visits) vs centralised

Same 590 held-out ADNI patients for every row. Federated models are trained on the other patients, split into three hospital nodes by ADNI site; each hospital keeps 20 % of its own patients as its test set and 15 % for validation, so federated models see fewer training patients than the centralised one. Every federated run hides random groups of tests during local training.

## Privacy setting chosen on the hospitals' validation patients

Candidates are the DP-SGD settings whose privacy budget is epsilon <= 5 at every hospital (delta 1e-5, clip 2.0, batch 16). Score = validation balanced accuracy + validation 24-month risk AUC; the held-out patients play no part in the choice.

| setting | validation balanced acc | validation 24-month AUC | largest epsilon |
|---|---|---|---|
| DP-SGD platform default for the unified network (federation.TASK_DEFAULTS) (chosen) | 0.723 | 0.842 | 2.08 |

## Held-out patients, all tests

| training | stage accuracy | stage balanced acc | stage AUC | 12-month risk AUC (MCI) | 24-month risk AUC (MCI) | 24-month balanced acc |
|---|---|---|---|---|---|---|
| centralised (prototype, no privacy noise) | 0.868 | 0.875 | 0.973 | 0.869 | 0.886 | 0.823 |
| federated FedAvg, no privacy noise | 0.861 | 0.868 | 0.973 | 0.871 | 0.888 | 0.827 |
| federated FedAvg + DP-SGD (chosen: DP-SGD platform default for the unified network (federation.TASK_DEFAULTS)) | 0.717 | 0.752 | 0.878 | 0.569 | 0.827 | 0.776 |

## Held-out patients, without MMSE and CDR-SB (they define the ADNI diagnosis)

| training | stage accuracy | stage balanced acc | stage AUC | 12-month risk AUC (MCI) | 24-month risk AUC (MCI) | 24-month balanced acc |
|---|---|---|---|---|---|---|
| centralised (prototype, no privacy noise) | 0.632 | 0.577 | 0.879 | 0.850 | 0.897 | 0.824 |
| federated FedAvg, no privacy noise | 0.564 | 0.594 | 0.821 | 0.848 | 0.900 | 0.808 |
| federated FedAvg + DP-SGD (chosen: DP-SGD platform default for the unified network (federation.TASK_DEFAULTS)) | 0.685 | 0.699 | 0.830 | 0.553 | 0.762 | 0.699 |

## Held-out patients, MRI + demographics only

| training | stage accuracy | stage balanced acc | stage AUC | 12-month risk AUC (MCI) | 24-month risk AUC (MCI) | 24-month balanced acc |
|---|---|---|---|---|---|---|
| centralised (prototype, no privacy noise) | 0.517 | 0.576 | 0.738 | 0.742 | 0.785 | 0.726 |
| federated FedAvg, no privacy noise | 0.527 | 0.571 | 0.720 | 0.735 | 0.768 | 0.598 |
| federated FedAvg + DP-SGD (chosen: DP-SGD platform default for the unified network (federation.TASK_DEFAULTS)) | 0.497 | 0.400 | 0.654 | 0.500 | 0.559 | 0.572 |

The centralised 24-month balanced accuracy uses a Youden threshold; the federated rows use the federation's own threshold (lowest risk with pooled validation specificity >= 0.70).

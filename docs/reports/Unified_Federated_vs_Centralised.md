# Unified network: federated vs centralised

Same 590 held-out ADNI patients for every row. Federated models are trained on the other patients, split into three hospital nodes by ADNI site; each hospital keeps 20 % of its own patients as its test set and 15 % for validation, so federated models see fewer training patients than the centralised one. Every federated run hides random groups of tests during local training.

## Privacy setting chosen on the hospitals' validation patients

Candidates are the DP-SGD settings whose privacy budget is epsilon <= 5 at every hospital (delta 1e-5, clip 2.0, batch 16). Score = validation balanced accuracy + validation 24-month risk AUC; the held-out patients play no part in the choice.

| setting | validation balanced acc | validation 24-month AUC | largest epsilon |
|---|---|---|---|
| DP-SGD width 64/32, noise 2.0, 30 rounds x 1 epochs, lr 0.05 (chosen) | 0.712 | 0.866 | 3.97 |
| DP-SGD width 64/32, noise 1.5, 20 rounds x 1 epochs, lr 0.05 | 0.705 | 0.846 | 4.80 |
| DP-SGD width 64/32, noise 1.5, 20 rounds x 1 epochs, lr 0.1 | 0.715 | 0.802 | 4.80 |
| DP-SGD width 256/128, noise 1.5, 20 rounds x 1 epochs, lr 0.05 | 0.730 | 0.778 | 4.80 |
| DP-SGD width 256/128, noise 2.0, 30 rounds x 1 epochs, lr 0.05 | 0.711 | 0.752 | 3.97 |
| DP-SGD width 64/32, noise 2.0, 30 rounds x 1 epochs, lr 0.1 | 0.668 | 0.765 | 3.97 |
| DP-SGD width 64/32, noise 2.5, 30 rounds x 2 epochs, lr 0.05 | 0.666 | 0.760 | 4.33 |
| DP-SGD width 256/128, noise 1.5, 20 rounds x 1 epochs, lr 0.1 | 0.716 | 0.580 | 4.80 |
| DP-SGD width 256/128, noise 2.5, 30 rounds x 2 epochs, lr 0.05 | 0.690 | 0.597 | 4.33 |
| DP-SGD width 256/128, noise 2.0, 30 rounds x 1 epochs, lr 0.1 | 0.704 | 0.562 | 3.97 |
| DP-SGD width 256/128, noise 2.5, 30 rounds x 2 epochs, lr 0.1 | 0.675 | 0.556 | 4.33 |
| DP-SGD width 64/32, noise 2.5, 30 rounds x 2 epochs, lr 0.1 | 0.600 | 0.586 | 4.33 |

## Held-out patients, all tests

| training | stage accuracy | stage balanced acc | stage AUC | 12-month risk AUC (MCI) | 24-month risk AUC (MCI) | 24-month balanced acc |
|---|---|---|---|---|---|---|
| centralised (prototype, no privacy noise) | 0.868 | 0.875 | 0.973 | 0.869 | 0.886 | 0.823 |
| federated FedAvg, no privacy noise | 0.880 | 0.882 | 0.976 | 0.850 | 0.888 | 0.815 |
| federated FedAvg + DP-SGD (chosen: DP-SGD width 64/32, noise 2.0, 30 rounds x 1 epochs, lr 0.05) | 0.697 | 0.748 | 0.875 | 0.778 | 0.811 | 0.746 |

## Held-out patients, without MMSE and CDR-SB (they define the ADNI diagnosis)

| training | stage accuracy | stage balanced acc | stage AUC | 12-month risk AUC (MCI) | 24-month risk AUC (MCI) | 24-month balanced acc |
|---|---|---|---|---|---|---|
| centralised (prototype, no privacy noise) | 0.632 | 0.577 | 0.879 | 0.850 | 0.897 | 0.824 |
| federated FedAvg, no privacy noise | 0.559 | 0.521 | 0.835 | 0.837 | 0.887 | 0.815 |
| federated FedAvg + DP-SGD (chosen: DP-SGD width 64/32, noise 2.0, 30 rounds x 1 epochs, lr 0.05) | 0.639 | 0.653 | 0.796 | 0.705 | 0.760 | 0.700 |

## Held-out patients, MRI + demographics only

| training | stage accuracy | stage balanced acc | stage AUC | 12-month risk AUC (MCI) | 24-month risk AUC (MCI) | 24-month balanced acc |
|---|---|---|---|---|---|---|
| centralised (prototype, no privacy noise) | 0.517 | 0.576 | 0.738 | 0.742 | 0.785 | 0.726 |
| federated FedAvg, no privacy noise | 0.564 | 0.590 | 0.754 | 0.710 | 0.771 | 0.593 |
| federated FedAvg + DP-SGD (chosen: DP-SGD width 64/32, noise 2.0, 30 rounds x 1 epochs, lr 0.05) | 0.527 | 0.532 | 0.690 | 0.692 | 0.767 | 0.703 |

The centralised 24-month balanced accuracy uses a Youden threshold; the federated rows use the federation's own threshold (lowest risk with pooled validation specificity >= 0.70).

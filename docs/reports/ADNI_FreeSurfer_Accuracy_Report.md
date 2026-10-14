# ADNI FreeSurfer model v1.10: accuracy report

Trained 2026-10-12. 2793 ADNI patients (first diagnosed scan each; CN 1200, MCI 1203, AD 390), 181 features (ComBat-harmonised FreeSurfer volumes / ICV, cortical thickness, age, sex). Held-out: 558 patients, never used for training or model choice.
## Summary

| task | model | held-out accuracy | held-out balanced acc | held-out AUC | all-patient CV accuracy |
|---|---|---|---|---|---|
| cn_vs_ad | svm_rbf on roi features | 0.943 | 0.906 | 0.958 | 0.927 ± 0.002 |
| cn_vs_impaired | grad_boost on all features | 0.717 | 0.718 | 0.798 | 0.721 ± 0.006 |
| 3class | ensemble on all features | 0.640 | 0.584 | 0.780 | 0.613 ± 0.003 |

The saved model per task is the one chosen by CV (file in models/adni_freesurfer/). For comparison, the best logistic regression on the same held-out patients:

| task | model | held-out accuracy | held-out balanced acc | held-out AUC |
|---|---|---|---|---|
| cn_vs_ad | logreg_C0.2 on roi features | 0.921 | 0.879 | 0.948 |
| cn_vs_impaired | logreg_C0.01 on all features | 0.737 | 0.732 | 0.791 |
| 3class | logreg_C0.01 on all features | 0.620 | 0.576 | 0.770 |

## CN vs AD (MCI left out): dev 1274 patients [966, 308], held-out 316 patients [234, 82] (CN/AD)

| features | model (5x repeated 5-fold CV on dev) | accuracy | balanced acc | AUC |
|---|---|---|---|---|
| all (181) | logreg_C0.01 | 0.920 ± 0.002 | 0.861 | 0.942 |
| all (181) | logreg_C0.05 | 0.917 ± 0.001 | 0.867 | 0.939 |
| all (181) | logreg_C0.2 | 0.905 ± 0.002 | 0.857 | 0.929 |
| all (181) | svm_rbf | 0.919 ± 0.003 | 0.874 | 0.937 |
| all (181) | random_forest | 0.908 ± 0.001 | 0.847 | 0.938 |
| all (181) | grad_boost | 0.908 ± 0.005 | 0.851 | 0.938 |
| all (181) | ensemble | 0.922 ± 0.003 | 0.872 | 0.943 |
| roi (68) | logreg_C0.01 | 0.913 ± 0.003 | 0.850 | 0.939 |
| roi (68) | logreg_C0.05 | 0.919 ± 0.001 | 0.867 | 0.941 |
| roi (68) | logreg_C0.2 | 0.918 ± 0.002 | 0.868 | 0.939 |
| roi (68) | svm_rbf | 0.922 ± 0.001 | 0.875 | 0.933 |
| roi (68) | random_forest | 0.909 ± 0.002 | 0.851 | 0.939 |
| roi (68) | grad_boost | 0.907 ± 0.004 | 0.853 | 0.942 |
| roi (68) | ensemble | 0.922 ± 0.003 | 0.873 | 0.943 |

chosen by dev CV: **svm_rbf on roi features**. Held-out test: accuracy **0.943**, balanced accuracy 0.906, AUC 0.958
```
              precision    recall  f1-score   support

          CN      0.943     0.983     0.962       234
          AD      0.944     0.829     0.883        82

    accuracy                          0.943       316
   macro avg      0.944     0.906     0.923       316
weighted avg      0.943     0.943     0.942       316

confusion (rows = true, cols = predicted)
[[230   4]
 [ 14  68]]
```
All 1590 patients, 10x repeated 5-fold CV with svm_rbf on roi features: accuracy 0.927 ± 0.002, balanced accuracy 0.883, AUC 0.939
Best logistic regression for comparison (logreg_C0.2 on roi features): held-out accuracy 0.921, balanced accuracy 0.879, AUC 0.948

## CN vs impaired (MCI + AD): dev 2235 patients [966, 1269], held-out 558 patients [234, 324] (CN/Impaired)

| features | model (5x repeated 5-fold CV on dev) | accuracy | balanced acc | AUC |
|---|---|---|---|---|
| all (181) | logreg_C0.01 | 0.707 ± 0.003 | 0.702 | 0.783 |
| all (181) | logreg_C0.05 | 0.705 ± 0.004 | 0.700 | 0.778 |
| all (181) | logreg_C0.2 | 0.701 ± 0.007 | 0.696 | 0.774 |
| all (181) | svm_rbf | 0.702 ± 0.002 | 0.696 | 0.778 |
| all (181) | random_forest | 0.704 ± 0.003 | 0.704 | 0.783 |
| all (181) | grad_boost | 0.721 ± 0.002 | 0.721 | 0.793 |
| all (181) | ensemble | 0.713 ± 0.003 | 0.709 | 0.789 |
| roi (68) | logreg_C0.01 | 0.701 ± 0.002 | 0.697 | 0.780 |
| roi (68) | logreg_C0.05 | 0.702 ± 0.001 | 0.699 | 0.779 |
| roi (68) | logreg_C0.2 | 0.700 ± 0.002 | 0.697 | 0.777 |
| roi (68) | svm_rbf | 0.706 ± 0.003 | 0.701 | 0.778 |
| roi (68) | random_forest | 0.711 ± 0.001 | 0.712 | 0.786 |
| roi (68) | grad_boost | 0.716 ± 0.002 | 0.718 | 0.790 |
| roi (68) | ensemble | 0.711 ± 0.004 | 0.709 | 0.788 |

chosen by dev CV: **grad_boost on all features**. Held-out test: accuracy **0.717**, balanced accuracy 0.718, AUC 0.798
```
              precision    recall  f1-score   support

          CN      0.644     0.726     0.683       234
    Impaired      0.782     0.710     0.744       324

    accuracy                          0.717       558
   macro avg      0.713     0.718     0.714       558
weighted avg      0.724     0.717     0.719       558

confusion (rows = true, cols = predicted)
[[170  64]
 [ 94 230]]
```
All 2793 patients, 10x repeated 5-fold CV with grad_boost on all features: accuracy 0.721 ± 0.006, balanced accuracy 0.723, AUC 0.795
Best logistic regression for comparison (logreg_C0.01 on all features): held-out accuracy 0.737, balanced accuracy 0.732, AUC 0.791

## CN / MCI / AD: dev 2235 patients [966, 961, 308], held-out 558 patients [234, 242, 82] (CN/MCI/AD)

| features | model (5x repeated 5-fold CV on dev) | accuracy | balanced acc | AUC |
|---|---|---|---|---|
| all (181) | logreg_C0.01 | 0.601 ± 0.002 | 0.559 | 0.760 |
| all (181) | logreg_C0.05 | 0.589 ± 0.002 | 0.557 | 0.751 |
| all (181) | logreg_C0.2 | 0.581 ± 0.005 | 0.553 | 0.744 |
| all (181) | svm_rbf | 0.590 ± 0.004 | 0.531 | 0.757 |
| all (181) | random_forest | 0.598 ± 0.002 | 0.518 | 0.761 |
| all (181) | grad_boost | 0.591 ± 0.005 | 0.535 | 0.754 |
| all (181) | ensemble | 0.607 ± 0.005 | 0.555 | 0.766 |
| roi (68) | logreg_C0.01 | 0.594 ± 0.004 | 0.540 | 0.761 |
| roi (68) | logreg_C0.05 | 0.591 ± 0.003 | 0.546 | 0.758 |
| roi (68) | logreg_C0.2 | 0.587 ± 0.002 | 0.544 | 0.755 |
| roi (68) | svm_rbf | 0.595 ± 0.004 | 0.530 | 0.758 |
| roi (68) | random_forest | 0.602 ± 0.006 | 0.532 | 0.762 |
| roi (68) | grad_boost | 0.593 ± 0.007 | 0.541 | 0.757 |
| roi (68) | ensemble | 0.600 ± 0.002 | 0.538 | 0.767 |

chosen by dev CV: **ensemble on all features**. Held-out test: accuracy **0.640**, balanced accuracy 0.584, AUC 0.780
```
              precision    recall  f1-score   support

          CN      0.662     0.769     0.711       234
         MCI      0.601     0.603     0.602       242
          AD      0.721     0.378     0.496        82

    accuracy                          0.640       558
   macro avg      0.661     0.584     0.603       558
weighted avg      0.644     0.640     0.632       558

confusion (rows = true, cols = predicted)
[[180  53   1]
 [ 85 146  11]
 [  7  44  31]]
```
All 2793 patients, 10x repeated 5-fold CV with ensemble on all features: accuracy 0.613 ± 0.003, balanced accuracy 0.563, AUC 0.772
Best logistic regression for comparison (logreg_C0.01 on all features): held-out accuracy 0.620, balanced accuracy 0.576, AUC 0.770

## Transfer: trained on ADNI, scored on OASIS-1 (175 shared measurements, raw not ComBat)

| task | normalisation | OASIS-1 patients | accuracy | balanced acc | AUC |
|---|---|---|---|---|---|
| CN vs AD | none | 158 | 0.437 | 0.633 | 0.881 |
| CN vs AD | site controls | 158 | 0.937 | 0.800 | 0.881 |
| CN vs impaired (MCI/CDR 0.5 + AD) | none | 226 | 0.460 | 0.541 | 0.796 |
| CN vs impaired (MCI/CDR 0.5 + AD) | site controls | 226 | 0.717 | 0.719 | 0.806 |

## Limitations

- ComBat harmonisation was fitted by ADSP-PHC on all ADNI scans, test patients included; the raw (un-harmonised) transfer table above is free of that.
- ADNI diagnoses come from clinical assessment that includes cognitive tests, so MCI vs CN is partly a cognitive distinction that structural MRI can only partly see.
- One scan per patient; later visits are not used.
- A new scan must go through FreeSurfer (or FastSurfer) before this model can score it.
- ADNI participant data stays under the ADNI data use agreement: only aggregate results and model weights are in this repository.
- Research prototype, not for diagnosis.

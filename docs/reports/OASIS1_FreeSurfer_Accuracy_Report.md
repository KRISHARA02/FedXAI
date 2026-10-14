# OASIS-1 FreeSurfer model v1.10: accuracy report

Trained 2026-10-12. 226 patients with CDR, 259 features (aseg volumes / ICV, aparc thickness, grey volume and area per region, age, sex). Held-out: 45 of the 47 earlier OASIS-1 test patients (the rest have no FreeSurfer output in the release).
## Summary

| task | model | held-out accuracy | held-out balanced acc | held-out AUC | all-patient CV accuracy |
|---|---|---|---|---|---|
| binary_mri | logreg_C0.05 on roi features | 0.844 | 0.833 | 0.856 | 0.800 ± 0.012 |
| cn_vs_ad_mri | logreg_C0.2 on all features | 0.906 | 0.863 | 0.896 | 0.897 ± 0.018 |
| 3class_mri | logreg_C0.05 on roi features | 0.711 | 0.529 | 0.800 | 0.693 ± 0.014 |
| binary_mri_mmse | logreg_C0.05 on roi features | 0.867 | 0.852 | 0.916 | 0.828 ± 0.008 |
| 3class_mri_mmse | logreg_C0.2 on roi features | 0.733 | 0.542 | 0.826 | 0.730 ± 0.012 |

## CN vs dementia (CDR 0 vs CDR >= 0.5), MRI + age/sex: dev 181 patients [106, 75], held-out 45 patients [27, 18] (CN/Dementia)

| features | model (5x repeated 5-fold CV on dev) | accuracy | balanced acc | AUC |
|---|---|---|---|---|
| all (259) | logreg_C0.01 | 0.761 ± 0.013 | 0.749 | 0.862 |
| all (259) | logreg_C0.05 | 0.779 ± 0.009 | 0.768 | 0.862 |
| all (259) | logreg_C0.2 | 0.772 ± 0.012 | 0.763 | 0.853 |
| all (259) | svm_rbf | 0.764 ± 0.010 | 0.757 | 0.850 |
| all (259) | random_forest | 0.782 ± 0.012 | 0.778 | 0.857 |
| all (259) | grad_boost | 0.745 ± 0.017 | 0.734 | 0.824 |
| all (259) | ensemble | 0.775 ± 0.006 | 0.767 | 0.866 |
| roi (69) | logreg_C0.01 | 0.790 ± 0.006 | 0.783 | 0.865 |
| roi (69) | logreg_C0.05 | 0.802 ± 0.008 | 0.792 | 0.871 |
| roi (69) | logreg_C0.2 | 0.790 ± 0.024 | 0.778 | 0.858 |
| roi (69) | svm_rbf | 0.794 ± 0.011 | 0.788 | 0.858 |
| roi (69) | random_forest | 0.787 ± 0.006 | 0.782 | 0.861 |
| roi (69) | grad_boost | 0.746 ± 0.018 | 0.734 | 0.831 |
| roi (69) | ensemble | 0.792 ± 0.012 | 0.786 | 0.871 |

chosen by dev CV: **logreg_C0.05 on roi features**. Held-out test: accuracy **0.844**, balanced accuracy 0.833, AUC 0.856
```
              precision    recall  f1-score   support

          CN      0.857     0.889     0.873        27
    Dementia      0.824     0.778     0.800        18

    accuracy                          0.844        45
   macro avg      0.840     0.833     0.836        45
weighted avg      0.844     0.844     0.844        45

confusion (rows = true, cols = predicted)
[[24  3]
 [ 4 14]]
```
All 226 patients, 10x repeated 5-fold CV with logreg_C0.05 on roi features: accuracy 0.800 ± 0.012, balanced accuracy 0.788, AUC 0.869

## CN vs AD (CDR 0 vs CDR >= 1, CDR 0.5 left out), MRI + age/sex: dev 126 patients [106, 20], held-out 32 patients [27, 5] (CN/AD)

| features | model (5x repeated 5-fold CV on dev) | accuracy | balanced acc | AUC |
|---|---|---|---|---|
| all (259) | logreg_C0.01 | 0.887 ± 0.006 | 0.714 | 0.910 |
| all (259) | logreg_C0.05 | 0.900 ± 0.008 | 0.770 | 0.898 |
| all (259) | logreg_C0.2 | 0.905 ± 0.017 | 0.789 | 0.891 |
| all (259) | svm_rbf | 0.887 ± 0.012 | 0.718 | 0.867 |
| all (259) | random_forest | 0.898 ± 0.008 | 0.725 | 0.904 |
| all (259) | grad_boost | 0.849 ± 0.025 | 0.687 | 0.861 |
| all (259) | ensemble | 0.889 ± 0.009 | 0.723 | 0.898 |
| roi (69) | logreg_C0.01 | 0.890 ± 0.003 | 0.696 | 0.909 |
| roi (69) | logreg_C0.05 | 0.900 ± 0.006 | 0.754 | 0.903 |
| roi (69) | logreg_C0.2 | 0.879 ± 0.006 | 0.742 | 0.874 |
| roi (69) | svm_rbf | 0.898 ± 0.013 | 0.737 | 0.843 |
| roi (69) | random_forest | 0.900 ± 0.004 | 0.738 | 0.881 |
| roi (69) | grad_boost | 0.879 ± 0.011 | 0.750 | 0.894 |
| roi (69) | ensemble | 0.902 ± 0.008 | 0.747 | 0.877 |

chosen by dev CV: **logreg_C0.2 on all features**. Held-out test: accuracy **0.906**, balanced accuracy 0.863, AUC 0.896
```
              precision    recall  f1-score   support

          CN      0.962     0.926     0.943        27
          AD      0.667     0.800     0.727         5

    accuracy                          0.906        32
   macro avg      0.814     0.863     0.835        32
weighted avg      0.915     0.906     0.910        32

confusion (rows = true, cols = predicted)
[[25  2]
 [ 1  4]]
```
All 158 patients, 10x repeated 5-fold CV with logreg_C0.2 on all features: accuracy 0.897 ± 0.018, balanced accuracy 0.757, AUC 0.891

## CN / very mild (CDR 0.5) / AD (CDR >= 1), MRI + age/sex: dev 181 patients [106, 55, 20], held-out 45 patients [27, 13, 5] (CN/MCI/AD)

| features | model (5x repeated 5-fold CV on dev) | accuracy | balanced acc | AUC |
|---|---|---|---|---|
| all (259) | logreg_C0.01 | 0.664 ± 0.013 | 0.466 | 0.805 |
| all (259) | logreg_C0.05 | 0.663 ± 0.014 | 0.498 | 0.781 |
| all (259) | logreg_C0.2 | 0.645 ± 0.024 | 0.493 | 0.765 |
| all (259) | svm_rbf | 0.690 ± 0.017 | 0.500 | 0.802 |
| all (259) | random_forest | 0.670 ± 0.013 | 0.469 | 0.810 |
| all (259) | grad_boost | 0.632 ± 0.024 | 0.451 | 0.732 |
| all (259) | ensemble | 0.677 ± 0.021 | 0.482 | 0.810 |
| roi (69) | logreg_C0.01 | 0.681 ± 0.014 | 0.477 | 0.818 |
| roi (69) | logreg_C0.05 | 0.704 ± 0.011 | 0.523 | 0.806 |
| roi (69) | logreg_C0.2 | 0.686 ± 0.015 | 0.517 | 0.779 |
| roi (69) | svm_rbf | 0.705 ± 0.012 | 0.506 | 0.797 |
| roi (69) | random_forest | 0.666 ± 0.008 | 0.488 | 0.806 |
| roi (69) | grad_boost | 0.604 ± 0.024 | 0.431 | 0.744 |
| roi (69) | ensemble | 0.692 ± 0.016 | 0.495 | 0.813 |

chosen by dev CV: **logreg_C0.05 on roi features**. Held-out test: accuracy **0.711**, balanced accuracy 0.529, AUC 0.800
```
              precision    recall  f1-score   support

          CN      0.758     0.926     0.833        27
         MCI      0.667     0.462     0.545        13
          AD      0.333     0.200     0.250         5

    accuracy                          0.711        45
   macro avg      0.586     0.529     0.543        45
weighted avg      0.684     0.711     0.685        45

confusion (rows = true, cols = predicted)
[[25  1  1]
 [ 6  6  1]
 [ 2  2  1]]
```
All 226 patients, 10x repeated 5-fold CV with logreg_C0.05 on roi features: accuracy 0.693 ± 0.014, balanced accuracy 0.524, AUC 0.819

## CN vs dementia, MRI + age/sex + MMSE (not imaging-only): dev 181 patients [106, 75], held-out 45 patients [27, 18] (CN/Dementia)

| features | model (5x repeated 5-fold CV on dev) | accuracy | balanced acc | AUC |
|---|---|---|---|---|
| all (260) | logreg_C0.01 | 0.776 ± 0.007 | 0.764 | 0.878 |
| all (260) | logreg_C0.05 | 0.801 ± 0.008 | 0.791 | 0.886 |
| all (260) | logreg_C0.2 | 0.799 ± 0.004 | 0.790 | 0.882 |
| all (260) | svm_rbf | 0.777 ± 0.007 | 0.770 | 0.866 |
| all (260) | random_forest | 0.807 ± 0.008 | 0.804 | 0.879 |
| all (260) | grad_boost | 0.824 ± 0.010 | 0.813 | 0.889 |
| all (260) | ensemble | 0.796 ± 0.007 | 0.789 | 0.886 |
| roi (70) | logreg_C0.01 | 0.802 ± 0.011 | 0.793 | 0.885 |
| roi (70) | logreg_C0.05 | 0.829 ± 0.006 | 0.818 | 0.902 |
| roi (70) | logreg_C0.2 | 0.830 ± 0.010 | 0.816 | 0.897 |
| roi (70) | svm_rbf | 0.815 ± 0.011 | 0.808 | 0.889 |
| roi (70) | random_forest | 0.801 ± 0.009 | 0.797 | 0.896 |
| roi (70) | grad_boost | 0.827 ± 0.004 | 0.819 | 0.894 |
| roi (70) | ensemble | 0.815 ± 0.010 | 0.807 | 0.903 |

chosen by dev CV: **logreg_C0.05 on roi features**. Held-out test: accuracy **0.867**, balanced accuracy 0.852, AUC 0.916
```
              precision    recall  f1-score   support

          CN      0.862     0.926     0.893        27
    Dementia      0.875     0.778     0.824        18

    accuracy                          0.867        45
   macro avg      0.869     0.852     0.858        45
weighted avg      0.867     0.867     0.865        45

confusion (rows = true, cols = predicted)
[[25  2]
 [ 4 14]]
```
All 226 patients, 10x repeated 5-fold CV with logreg_C0.05 on roi features: accuracy 0.828 ± 0.008, balanced accuracy 0.816, AUC 0.906

## CN / MCI / AD, MRI + age/sex + MMSE (not imaging-only): dev 181 patients [106, 55, 20], held-out 45 patients [27, 13, 5] (CN/MCI/AD)

| features | model (5x repeated 5-fold CV on dev) | accuracy | balanced acc | AUC |
|---|---|---|---|---|
| all (260) | logreg_C0.01 | 0.678 ± 0.015 | 0.483 | 0.821 |
| all (260) | logreg_C0.05 | 0.678 ± 0.024 | 0.531 | 0.806 |
| all (260) | logreg_C0.2 | 0.677 ± 0.023 | 0.535 | 0.795 |
| all (260) | svm_rbf | 0.702 ± 0.019 | 0.512 | 0.817 |
| all (260) | random_forest | 0.688 ± 0.007 | 0.491 | 0.833 |
| all (260) | grad_boost | 0.688 ± 0.017 | 0.514 | 0.817 |
| all (260) | ensemble | 0.685 ± 0.022 | 0.492 | 0.832 |
| roi (70) | logreg_C0.01 | 0.708 ± 0.010 | 0.520 | 0.840 |
| roi (70) | logreg_C0.05 | 0.718 ± 0.017 | 0.551 | 0.843 |
| roi (70) | logreg_C0.2 | 0.718 ± 0.020 | 0.578 | 0.832 |
| roi (70) | svm_rbf | 0.720 ± 0.023 | 0.529 | 0.832 |
| roi (70) | random_forest | 0.699 ± 0.018 | 0.529 | 0.839 |
| roi (70) | grad_boost | 0.692 ± 0.023 | 0.550 | 0.815 |
| roi (70) | ensemble | 0.720 ± 0.016 | 0.539 | 0.848 |

chosen by dev CV: **logreg_C0.2 on roi features**. Held-out test: accuracy **0.733**, balanced accuracy 0.542, AUC 0.826
```
              precision    recall  f1-score   support

          CN      0.812     0.963     0.881        27
         MCI      0.600     0.462     0.522        13
          AD      0.333     0.200     0.250         5

    accuracy                          0.733        45
   macro avg      0.582     0.542     0.551        45
weighted avg      0.698     0.733     0.707        45

confusion (rows = true, cols = predicted)
[[26  1  0]
 [ 5  6  2]
 [ 1  3  1]]
```
All 226 patients, 10x repeated 5-fold CV with logreg_C0.2 on roi features: accuracy 0.730 ± 0.012, balanced accuracy 0.594, AUC 0.847

## Limitations

- The held-out set is small (45 patients; 32 for CN vs AD with only 5 AD), so one patient moves held-out accuracy by 2-3 points. The all-patient repeated CV figure is the steadier estimate.
- CN vs AD is imbalanced (always answering CN scores about 0.81), so read its balanced accuracy too.
- CDR 0.5 brains are close to normal; telling them apart from CN or AD with MRI alone is the hard part.
- Features come from OASIS's own FreeSurfer runs. A new scan must go through FreeSurfer (or FastSurfer) before this model can score it, and other scanners/sites will shift the measurements.
- Research prototype, not for diagnosis.

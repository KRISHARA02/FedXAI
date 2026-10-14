# FedXAI single neural network (v1.10): build report

Trained 2026-10-12 by `scripts/train_unified_model.py` on real ADNI data. Status: **prototype**. The model is trained, saved and evaluated, but it is not yet part of the platform (federated training, registry, clinician screens). Research prototype, not for diagnosis.

## 1. Purpose

FedXAI has two clinical goals:

1. Predict whether a patient will develop Alzheimer's dementia within the next 12 or 24 months.
2. Tell the doctor the patient's current stage: cognitively normal (CN), mild cognitive impairment (MCI) or Alzheimer's dementia (AD).

The platform currently answers these with two separate networks, and the progression network only runs after the doctor has recorded an MCI diagnosis. The single network replaces both: **one model, one prediction step, both answers**, from whatever tests the patient has. The doctor selects nothing.

## 2. What the model returns

For one patient visit, in a single forward pass:

| Output | Example |
|---|---|
| Current stage | Normal 8% · MCI 71% · Alzheimer's 21% |
| Risk of developing Alzheimer's within 12 months | 18% |
| Risk of developing Alzheimer's within 24 months | 34% |

The 24-month risk is built so it can never be lower than the 12-month risk.

## 3. Inputs

The platform's 27 clinical measurements. **Any of them may be missing.**

| Group | Measurements |
|---|---|
| Demographics | age, sex, years of education |
| Cognitive tests | MMSE, MoCA, ADAS-Cog 13, CDR sum of boxes, FAQ, RAVLT immediate recall, RAVLT forgetting |
| Genetics and fluid | APOE e4 alleles, CSF Abeta42, CSF p-tau181, CSF total tau, plasma p-tau217 |
| MRI volumes | hippocampus, entorhinal cortex, ventricles, whole brain, amygdala (adjusted for head size) |
| MRI cortical thickness | entorhinal, parahippocampal, fusiform, inferior temporal, middle temporal, precuneus, inferior parietal |

Each measurement enters as two numbers: its standardised value and a "not measured" flag. This is exactly the input format of the platform's `FeaturePreprocessor`, so the model plugs into the existing preprocessing unchanged.

## 4. Architecture

```
27 values + 27 "not measured" flags (54 inputs)
                 |
   shared body: 256 -> 128 neurons (ReLU, 30 % dropout)
                 |
        +--------+---------+
   stage head          risk head
   CN / MCI / AD       12-month and 24-month conversion
   (softmax)           (24-month = 12-month + non-negative step)
```

- One shared body learns both questions; two small heads give the answers.
- No batch normalisation, so the network is compatible with the federation's privacy-protected training (DP-SGD).
- Five copies of the network, trained from different random starts, are averaged. It is still one model file and one prediction call; averaging makes answers steadier (one copy alone varies by about 1 to 4 points between starts).

## 5. Training data

Real ADNI data from the ADNIMERGE2 package, built with the platform's own cohort code (`app/ml/data/adni.py`).

| | Patients |
|---|---|
| All patients (baseline visit) | 2,958 |
| Cognitively normal | 1,203 |
| Mild cognitive impairment | 1,292 |
| Alzheimer's dementia | 463 |

Labels:

- **Stage:** ADNI's clinical diagnosis at the baseline visit.
- **Conversion:** dementia diagnosed at any visit within 12 or 24 months. Patients with shorter follow-up and no conversion are left out of that output only.

| Horizon | MCI patients with a known outcome | Converted | CN patients with a known outcome | Converted |
|---|---|---|---|---|
| 12 months | 1,118 | 134 | 981 | 0 |
| 24 months | 941 | 252 | 802 | 3 |

## 6. How it was trained

- **Hidden tests:** during training, groups of tests (cognitive, fluid, MRI volumes, MRI thickness) are hidden for random patients, so the model learns to answer from incomplete data. A patient with only an MRI and age still gets a sound answer.
- **Class weighting:** rare outcomes (Alzheimer's, converters) count more, so the model does not simply answer "normal".
- **Early stopping:** training stops when a separate 15 % of patients stops improving, which prevents memorising.
- **Settings:** AdamW optimiser, learning rate 0.001, weight decay 0.0001, batches of 64, up to 400 epochs, patience 40.
- **Choices made on validation patients only:** network width (256/128 vs 128/64) and the balance between the two tasks were chosen on the early-stopping patients, never on the test patients.

## 7. How it was tested

- **590 held-out patients** (20 % of each stage, split by patient), never used for training, tuning or thresholds.
- **Three situations:** all tests available; MMSE and CDR-SB removed (ADNI uses them to make the diagnosis); MRI and demographics only.
- **Compared against:** the same network trained as two separate models (today's platform design), and logistic regression.
- **24-month decision threshold** chosen on the validation patients (Youden index).

## 8. Results (held-out patients)

| Situation | Stage accuracy | Stage balanced accuracy | Stage AUC | 12-month risk AUC | 24-month risk AUC | 24-month balanced accuracy |
|---|---|---|---|---|---|---|
| All tests | **86.8 %** | 87.5 % | 0.973 | 0.869 | **0.886** | 82.3 % |
| Without MMSE and CDR-SB | 63.2 % | 57.7 % | 0.879 | 0.850 | 0.897 | 82.4 % |
| MRI + demographics only | 51.7 % | 57.6 % | 0.738 | 0.742 | 0.785 | 72.6 % |

Risk scores are measured on MCI patients: 218 for 12 months (27 converted) and 181 for 24 months (46 converted). The 24-month threshold with all tests is 60 %.

Stage confusion with all tests (rows = true stage, columns = predicted):

| | predicted CN | predicted MCI | predicted AD |
|---|---|---|---|
| true CN | 227 | 13 | 0 |
| true MCI | 26 | 203 | 29 |
| true AD | 0 | 10 | 82 |

Healthy and Alzheimer's are never confused with each other; mistakes are on the MCI borderline, where clinicians also disagree.

## 9. Comparison with separate models

| Held-out patients | Single network | Two separate networks | Logistic regression |
|---|---|---|---|
| Stage, all tests | 86.8 % | 88.3 % | 88.6 % |
| Stage, without MMSE and CDR-SB | **63.2 %** | 54.7 % | 64.4 % |
| Stage, MRI + demographics only | 51.7 % | 55.3 % | 43.4 % |
| 24-month risk AUC (MCI) | 0.886 | 0.896 | 0.897 |
| 24-month risk balanced accuracy | 82.3 % | 83.2 % | 80.6 % |

The single network is within about 1.5 points of two separate networks when every test is available, about 8 points better when key tests are missing, and equal on the conversion risk. The differences with all tests are inside the variation between training runs.

## 10. How to read the results

- **The 24-month risk is the strongest result.** An AUC of 0.89 means the model ranks a future converter above a stable patient 89 % of the time. It holds without MMSE and CDR-SB, so it is not circular.
- **The 86.8 % stage accuracy is partly circular.** ADNI's diagnosis is made partly from MMSE and CDR, which are also inputs. Without them the figure is 63 %; from MRI alone, 52 %.
- **The risk applies to patients who are not demented yet, mainly MCI.** Almost no healthy patients converted within 24 months, so the risk is indicative only for patients who are most likely healthy. The platform shows a note in that case and hides the risk when Alzheimer's is the most likely stage.

## 11. Limitations

- Trained on one cohort (ADNI). Accuracy at a new hospital is unknown until tested there; comparing each hospital's measurements with its own healthy patients worked well for the ADNI-to-OASIS check on the FreeSurfer model.
- Baseline visits only; later visits are not yet used.
- Trained centrally, not yet through the federation with privacy protection.
- The platform's explanation step (which inputs drove the result) still has to be connected to both outputs.
- ADNI participant data stays under the ADNI data use agreement; only aggregate results and weights are kept in the repository.

## 12. Files

| File | Contents |
|---|---|
| `scripts/train_unified_model.py` | Training and evaluation script |
| `models/unified/unified_model.pt` | The five averaged networks (weights only; load with `torch.load(weights_only=True)`, no pickle) |
| `models/unified/preprocessor.json` | Frozen input processing (means, scales, missing rates) |
| `models/unified/summary.json` | All scores |
| `docs/reports/Unified_Model_Accuracy_Report.md` | Generated accuracy tables |
| `docs/reports/New_Neural_Network_Single_Build.md` | This document |

Retrain (ADNIMERGE2 tables exported with `scripts/extract_adnimerge.py`):

```
python scripts/train_unified_model.py <folder with the exported ADNI CSV tables>
```

## 13. Next steps to production

1. Replace the platform's two models (progression, staging) with this network: federated training, model registry, calibration, release gate, and explanations for both outputs.
2. Train it through the federation with privacy protection and compare with these centralised results.
3. Use later visits as well, to strengthen the 12- and 24-month risk.
4. Connect hospital systems (registration, vitals, lab, MRI) so the inputs fill in automatically and each patient's visit log shows progress over time.

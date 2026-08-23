# FedXAI: Project Roadmap & Phase Requirements Guide

This document defines the complete development roadmap for **FedXAI** (Privacy-Preserving Multimodal Deep Learning Framework for Alzheimer's Disease Diagnosis). It specifies the inputs required from the user before launching each phase, as well as the expected outputs and deliverables.

---

## 📊 Phase Implementation Status Matrix

| Phase | Phase Name | Status | Dependencies | Primary Deliverable |
| :---: | :--- | :---: | :--- | :--- |
| **Phase 0** | Project Foundation & Infrastructure | ✅ Completed | Python 3.11+, PyYAML | Modular tree, logging, seed, config parser |
| **Phase 1** | Data Pipeline & Mock ADNI Dataset | ✅ Completed | Phase 0 | MockADNIDataset, preprocessors, subject splitters |
| **Phase 2** | 3D Structural MRI Encoder | ✅ Completed | Phase 1 | 3D CNN MRIEncoder & MRINetwork (128d) |
| **Phase 3** | Clinical & Cognitive Network | ✅ Completed | Phase 1 | Tabular MLP ClinicalEncoder & Network (32d) |
| **Phase 4** | Multimodal Feature Fusion | ✅ Completed | Phase 2, 3 | MultimodalFusionModel (160d concatenation) |
| **Phase 5** | Centralized Training & Fullstack Service | ✅ Completed | Phase 4 | FastAPI backend, React dashboard, TrainingService |
| **Phase 6** | Explainable AI (Grad-CAM & SHAP) | ⏳ Next | Phase 4 | 3D Grad-CAM heatmaps & SHAP attributions |
| **Phase 7** | Federated Learning Simulation | 🔮 Planned | Phase 5 | FedAvg / FedProx multi-client FL orchestrator |
| **Phase 8** | Real ADNI Dataset Integration | 🔮 Planned | Phase 1, 7 | Real NIfTI / DICOM MRI + ADNI CSV pipelines |

---

## 📋 Detailed Phase Requirements & User Input Checklist

---

### 🔹 PHASE 6: EXPLAINABLE AI (Grad-CAM & SHAP) — *[NEXT PHASE]*

> **Goal**: Generate interpretable visual heatmaps for 3D MRI brain scans and feature importance rankings for clinical assessment metrics.

#### 📥 What is Required from You (User Inputs):
- [ ] **Prompt Instruction**: Prompt to initiate Phase 6 (e.g., *"Implement Phase 6: Explainability with Grad-CAM and SHAP"*).
- [ ] **Target MRI Layer for Grad-CAM**: Confirm layer (Default: Last 3D Convolution layer in `mri_encoder` - `features[-1].conv`).
- [ ] **SHAP Background Sample Count**: Number of background samples for KernelSHAP/Explainer (Default: 50 background samples).
- [ ] **Visualization Format**: Preferred format for saved heatmaps (Default: Matplotlib PNG slice overlays + JSON feature importance dicts).

#### 📤 Agent Deliverables:
- `ml/explainability/mri_gradcam.py`: 3D Grad-CAM generator mapping spatial activations to 3D MRI volumes.
- `ml/explainability/clinical_shap.py`: SHAP explainer computing feature importance scores for clinical tabular features (`mmse`, `cdr_sb`, `adas_cog13`, `faq`, `age`, `gender`, `apoe4`).
- `ml/explainability/multimodal_explainer.py`: Unified explainer returning joint visual & tabular attribution reports.
- Backend API endpoints: `GET /api/explainability/mri/{sample_id}` and `GET /api/explainability/clinical/{sample_id}`.
- React Frontend Tab: Interactive **Explainability** dashboard rendering 3D slice heatmaps and SHAP bar charts.

---

### 🔹 PHASE 7: FEDERATED LEARNING SIMULATION — *[UPCOMING]*

> **Goal**: Build a privacy-preserving decentralized federated learning orchestrator simulating distributed clinical centers without sharing raw patient data.

#### 📥 What is Required from You (User Inputs):
- [ ] **Number of Client Nodes**: How many simulated clients/hospitals (Default: 5 clients).
- [ ] **Data Partitioning Strategy**:
  - `IID`: Equal, independent label distribution across clients.
  - `Non-IID`: Heterogeneous class ratios per client (Simulating real-world hospital data skew).
- [ ] **Aggregation Algorithm**: Federation strategy preference (`FedAvg`, `FedProx`, or `FedOpt`).
- [ ] **Differential Privacy Parameters (Optional)**: Whether to enable DP noise injection (`noise_multiplier`, `clip_norm`).

#### 📤 Agent Deliverables:
- `ml/federated/client.py`: Local FL Client training logic.
- `ml/federated/server.py`: Central FL Server aggregator.
- `ml/federated/strategies/`: FedAvg & FedProx aggregation algorithms.
- `scripts/run_federated_simulation.py`: Federated training experiment runner comparing Centralized vs Federated metrics.
- Backend API endpoints: `POST /api/federated/start` and `GET /api/federated/status`.
- React Frontend Tab: Live **Federated Learning** simulation dashboard displaying client round progress and accuracy convergence curves.

---

### 🔹 PHASE 8: REAL ADNI DATASET INTEGRATION — *[UPCOMING]*

> **Goal**: Replace synthetic mock dataset abstractions with real ADNI 3D NIfTI (`.nii` / `.nii.gz`) structural MRI volumes and ADNI merged clinical CSV files.

#### 📥 What is Required from You (User Inputs):
- [ ] **Real ADNI Directory Path**: Absolute path to local ADNI raw image directory and clinical metadata CSV (e.g., `c:\data\ADNI\ADNIMERGED.csv` and `c:\data\ADNI\mri_nifti\`).
- [ ] **Target MRI Image Preprocessor**: Voxel resolution/resampling size (e.g., `(128, 128, 128)` or `(64, 64, 64)`) and skull-stripping/intensity normalization preferences.
- [ ] **Subject Match Column**: ID column linking CSV records to NIfTI files (e.g., `PTID` / `RID`).

#### 📤 Agent Deliverables:
- `ml/data/adni_dataset.py`: `ADNIDataset` implementing `BaseMultimodalDataset` interface for real NIfTI and CSV loading.
- `ml/data/nifti_preprocessor.py`: MONAI / NiBabel NIfTI reader, spatial resampler, and intensity z-score normalizer.
- Zero downstream code changes: All models, trainers, backend APIs, and frontend pages will seamlessly process real ADNI data.

---

## 💡 Quick Instructions for Giving Future Prompts

When you want to launch any phase, simply prompt:
> **"Implement Phase X: [Phase Name]"**

*(The agent will check this `REQUIREMENTS.md` file, confirm the required inputs, execute the phase modularly, and update status badges across the fullstack system).*

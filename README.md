# FedXAI: Privacy-Preserving Multimodal Deep Learning for Alzheimer's Disease Diagnosis

FedXAI is a research-grade machine learning framework designed for privacy-preserving multimodal deep learning to diagnose Alzheimer's disease using ADNI-style structural Magnetic Resonance Imaging (MRI) and clinical/cognitive assessment data.

## 📌 Project Overview
Alzheimer's Disease (AD) diagnosis benefits significantly from combining neuroimaging (3D structural MRI) with clinical and cognitive measurements (e.g., MMSE, CDR-SB, ADAS-Cog). However, aggregating patient neuroimaging and clinical records centrally raises strict privacy, data governance, and regulatory concerns (HIPAA / GDPR). 

**FedXAI** addresses these challenges by combining:
1. **Multimodal Deep Learning**: Fusing 3D MRI structural features with tabular clinical features.
2. **Federated Learning (FL)**: Enabling collaborative model training across decentralized clinical centers without transferring raw patient data.
3. **Explainable AI (XAI)**: Providing dual-modality explainability through 3D Grad-CAM (for spatial MRI neurodegeneration regions) and SHAP (for clinical feature attributions).

---

## 🏗️ Architecture & Project Structure

```
FedXAI/
├── data/
│   ├── raw/           # Raw data storage (ADNI / external)
│   ├── processed/     # Processed tensors & feature matrices
│   └── mock/          # Synthetic mock data for development
│
├── src/
│   ├── config/        # YAML configuration parser & manager
│   ├── data/          # Multimodal dataset & dataloader interfaces
│   ├── models/        # 3D CNN, Clinical MLP & Fusion architectures
│   ├── training/      # Centralized training engine & validation
│   ├── federated/     # FL server, clients, FedAvg/FedProx simulation
│   ├── explainability/# 3D Grad-CAM (MRI) & SHAP (Clinical) explainers
│   ├── evaluation/    # Metric evaluation & visualization tools
│   └── utils/         # Logger & seed reproducibility utilities
│
├── experiments/       # Checkpoints, metric history, & saved runs
├── notebooks/         # Exploratory analysis & visualization notebooks
├── configs/           # YAML configuration files (default.yaml)
├── tests/             # Automated unit & integration tests
├── scripts/           # Utility bash/powershell scripts
├── logs/              # Log files
│
├── .env.example       # Template environment variable configuration
├── .gitignore         # Git ignore policies
├── requirements.txt   # Core Python dependencies
├── README.md          # Project documentation
└── main.py            # Entry point & config verifier
```

---

## 🚀 Getting Started & Setup Instructions

### Prerequisites
- Python 3.11+
- Virtual environment tool (`venv`, `conda`, or `uv`)

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/user/FedXAI.git
   cd FedXAI
   ```

2. **Create and activate a Python virtual environment:**
   - **Linux / macOS:**
     ```bash
     python -m venv .venv
     source .venv/bin/activate
     ```
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Setup environment variables (optional):**
   ```bash
   cp .env.example .env
   ```

---

## 💻 Running the Project

To verify that the project configuration loads correctly:

```bash
python main.py
```

### Running Tests

Execute the automated test suite with pytest:

```bash
pytest tests/ -v
```

---

## 📅 Roadmap & Development Phases

| Phase | Description | Status |
| :--- | :--- | :---: |
| **Phase 0** | **Project Foundation & Infrastructure Setup** | 🟢 **Completed** |
| **Phase 1** | Synthetic / Mock Data Generator (3D MRI & Tabular Clinical) | 🟡 Planned |
| **Phase 2** | Multimodal Neural Network Architectures (3D CNN + Tabular MLP + Fusion) | ⚪ Planned |
| **Phase 3** | Centralized Baseline Training & Validation Engine | ⚪ Planned |
| **Phase 4** | Federated Learning Simulation Framework (FedAvg, FedProx, Differential Privacy) | ⚪ Planned |
| **Phase 5** | Explainability Integration (3D Grad-CAM for MRI & SHAP for Tabular Clinical) | ⚪ Planned |
| **Phase 6** | Comprehensive Evaluation, Metric Tracking & Visualization | ⚪ Planned |
| **Phase 7** | Real ADNI Data Pipelines & Preprocessing | ⚪ Planned |

---

## 📄 License
MIT License

# FedXAI: Privacy-Preserving Multimodal Deep Learning for Alzheimer's Disease Diagnosis

FedXAI is a comprehensive research-grade artificial intelligence framework designed for privacy-preserving multimodal deep learning to diagnose Alzheimer's disease using 3D structural Magnetic Resonance Imaging (MRI) and clinical/cognitive assessment data.

---

## 📌 Project Overview

Alzheimer's Disease (AD) diagnosis benefits significantly from combining neuroimaging (3D structural MRI) with clinical and cognitive measurements (e.g., MMSE, CDR-SB, ADAS-Cog). However, aggregating patient neuroimaging and clinical records centrally raises strict privacy, data governance, and regulatory concerns (HIPAA / GDPR). 

**FedXAI** addresses these challenges by integrating:
1. **Multimodal Deep Learning**: Fusing 3D ConvNeXt-style MRI structural encoders with tabular clinical neural networks.
2. **Distributed Federated Learning**: Enabling collaborative model training across decentralized clinical centers via FedAvg and gRPC transport without transferring raw patient data.
3. **Differential Privacy (DP)**: L2 norm update clipping, Gaussian noise addition, and Rényi DP privacy accounting.
4. **Explainable AI (XAI)**: Dual-modality explainability using 3D Grad-CAM (for spatial MRI neurodegeneration regions) and SHAP (for clinical feature attributions).
5. **Role-Based Authorization & Security Hardening**: Strict role permissions (`ADMIN`, `RESEARCHER`, `CLIENT`), input validation, rate limiting, and directory traversal protections.

---

## 🏗️ System Architecture & Structure

```text
FedXAI/
├── backend/
│   └── app/
│       ├── main.py                  # FastAPI Entry point & Security Middleware
│       ├── api/routes/              # REST Endpoints (health, training, federated, XAI)
│       ├── core/                    # Security, Role Authz, & Environment Config
│       ├── schemas/                 # Pydantic Input/Output Schemas & Validators
│       └── services/                # Training, FL, and XAI Service Managers
├── ml/
│   ├── models/                      # 3D MRI ConvNet, Clinical MLP, & Multimodal Fusion
│   ├── training/                    # PyTorch Trainers with cancellation support
│   ├── federated/                   # Aggregator, Client Engine, Privacy, & Validation
│   │   └── transport/               # gRPC Servicer, Client Node, & Protobuf Schemas
│   ├── explainability/              # 3D Grad-CAM & Tabular SHAP Explainers
│   └── utils/                       # Security Logger with secret/patient ID redaction
├── frontend/                        # React / Vite Interactive Dashboard
├── experiments/                     # Tracked experiment artifacts (checkpoints, metrics, logs)
├── configs/                         # YAML configuration files (default.yaml)
├── tests/                           # Complete pytest automated test suite (>65 tests)
├── .env.example                     # Environment variable template file
└── README.md                        # Project Documentation
```

---

## 🔒 Security & Production Hardening Summary

- **Authentication & Authorization**: Token-based role resolution (`ADMIN`, `RESEARCHER`, `CLIENT`, `ANONYMOUS`). Sensitive operations (starting training, cancelling jobs, requesting explanations) require `ADMIN` or `RESEARCHER` authorization.
- **Input Validation**: Pydantic validators reject unsupported model types, negative/zero epochs or batch sizes, invalid client counts, and `NaN`/`Infinity` floats.
- **Directory Traversal Protection**: Canonical path resolution restricts filesystem access strictly within `experiments/`, `data/`, and `checkpoints/`.
- **gRPC Transport Security**: Supports both local unencrypted communication and production mTLS/TLS credentials via environment variables.
- **Audit Logging & Redaction**: `logs/security_audit.log` records security events while automatically redacting patient IDs (`SUBJ_`), tokens, and private keys.

---

## 🚀 Getting Started & Execution Instructions

### Prerequisites
- Python 3.11+ (Python 3.13 supported)
- Virtual environment (`.venv`)

### Installation & Environment Setup

1. **Clone the repository:**
   ```powershell
   git clone https://github.com/user/FedXAI.git
   cd FedXAI
   ```

2. **Activate Virtual Environment & Install Dependencies:**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

3. **Configure Environment Variables:**
   ```powershell
   Copy-Item .env.example .env
   ```

---

## 💻 Running Services & Demonstrations

### 1. Run Automated Test Suite
```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```

### 2. Start Backend API Server
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --reload
```

### 3. Start Frontend Dashboard
```powershell
cd frontend
npm run dev
```

### 4. Run Federated gRPC Coordinator & Simulation
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_grpc_e2e.py -v
```

---

## ⚠️ Medical & Regulatory Disclaimer

> [!CAUTION]
> **FedXAI is an engineering and research prototype built for demonstration and benchmarking purposes.**
> This software has NOT been evaluated, certified, or cleared by the US Food and Drug Administration (FDA), European Medicines Agency (EMA), or any other regulatory authority as a clinical medical device. It must NOT be used for direct patient diagnosis, treatment planning, or clinical decision-making.

---

## 📄 License
MIT License


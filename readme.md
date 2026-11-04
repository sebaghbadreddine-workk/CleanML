# AutoDataPrep Studio
### Generic Data Preprocessing, Cleaning & ML Evaluation Web Application
*Master / Engineering S3 — Data Science Practical Work (TP 2)*

---

## 🌟 Executive Overview
**AutoDataPrep Studio** is a generic, domain-agnostic web application for automated Exploratory Data Analysis (EDA), Data Preprocessing & Cleaning, and Machine Learning Evaluation.

The application dynamically ingests any tabular dataset (CSV / Excel), detects statistical anomalies, suggests mathematically justified cleaning transformations, enforces strict **Anti-Data Leakage protocols (80% Train / 20% Test)**, and proves the business/ML value of the cleaning pipeline via an automated **Live Before-vs-After Model Performance Benchmark**.

---

## 🎨 Architectural Design & Thematic UI/UX

| Module / Tab | Accent Theme | Key Responsibilities |
| :--- | :--- | :--- |
| **Ingestion & Setup** | Slate / Indigo | File drag-and-drop (.csv, .xlsx, .xls), Supervised/Unsupervised mode, Target variable selection, and automatic 80/20 Anti-Data Leakage Partitioning. |
| **Tab 1: EDA** | **Ocean Blue** | Dimensions, memory footprint, inferred column types, summary statistics (Mean, Std, Min, Max, Quartiles, Skewness, Kurtosis), Anomaly Radar, Recharts distribution histograms, Tukey boxplot statistics, and Pearson/Spearman correlation rankings. |
| **Tab 2: Preprocessing** | **Emerald Green** | Feature control cards with statistical diagnostic justifications, Auto-ML recommended transformations, Option A (Accept), Option B (Manual dropdowns for Imputation, Scaling, Encoding, Outliers), Option C (Skip), and **Live Before/After distribution comparison previews**. |
| **Tab 3: Model Benchmark** | **Amber / Orange** | **Killer Feature**: Live before-vs-after comparison between a Raw Baseline Model (with `SimpleImputer` fallback) and the Cleaned Pipeline Model. Quantifies metric lift (Accuracy, F1-Score, ROC-AUC for classification; RMSE, R², MAE for regression) with feature importances. |
| **Tab 4: Safe Execution & Export** | **Deep Purple** | Verifies zero-leakage execution (`fit_transform` on Train, `transform` on Test), exports Cleaned Train/Test sets (CSV/Excel), and generates a multi-sheet **Styled OpenPyXL Audit Report** with Dark Navy headers and conditional formatting. |

---

## 🚀 Quick Start Guide

### 1. Prerequisites
- **Python 3.10+** (tested on Python 3.12)
- **Node.js 18+** (tested on Node.js 24)

### 2. Option A: Single-Command Launch (Unified Production Mode)
The frontend build is pre-compiled in `frontend/dist`. You can run both frontend and backend from a single Python server:

```powershell
# From the project root (code/)
python backend/main.py
```
Open your browser at: **[http://127.0.0.1:8000](http://127.0.0.1:8000)**

---

### 3. Option B: Full-Stack Development Mode (Hot Reload)

**Terminal 1 — Backend (FastAPI)**:
```powershell
python backend/main.py
```
*API docs available at: http://127.0.0.1:8000/docs*

**Terminal 2 — Frontend (Vite + React)**:
```powershell
cd frontend
npm run dev
```
*Frontend running at: http://localhost:5173 (auto-proxies `/api` requests to backend)*

---

## 🧪 Automated Verification & Test Scripts

Three comprehensive verification test suites are provided in `tests/`:

### 1. Primary Benchmark Test (Bank Fraud Dataset)
Executes the full pipeline on `Dataset_Fraude_Bancaire_complete (1).csv`:
```powershell
python tests/test_bank_fraud.py
```
*Validates: Ingestion, 80/20 train/test split, EDA diagnostics, recommendations, safe execution, model benchmarking, and OpenPyXL Excel report generation.*

### 2. Genericity & String-Numeric Parsing Test
Validates generic, domain-agnostic behavior on a second dataset containing currency symbols (`$`), spaces in numbers (` 1 200 `), percentages (`25.4%`), extreme outliers, and churn target:
```powershell
python tests/test_genericity.py
```
*Validates: 100% domain-agnostic parsing, string-to-numeric auto-cleaning, and leak-free execution.*

### 3. FastAPI REST Endpoints Integration Test
Tests all 10 API endpoints end-to-end:
```powershell
python tests/test_api_endpoints.py
```

---

## 📊 Formatted OpenPyXL Audit Report Structure
Generated workbooks (e.g. `data/Bank_Fraud_Audit_Report.xlsx`) include:
- **Dark Navy Headers (`#1E293B`)** with white bold text.
- **Conditional Formatting**:
  - Features with **Missing Values > 20%** highlighted in light red (`#FEE2E2`).
  - Clean / Normal features highlighted in light green (`#DCFCE7`).
- **4 Dedicated Sheets**:
  1. `Executive Summary`: Dataset metadata, shape, train/test partition, anomaly summary, and benchmark lift.
  2. `Feature-by-Feature Audit`: Feature name, semantic type, missing count/%, outliers, detected anomalies, system recommendation, user action, and audit status.
  3. `Model Benchmark`: Raw baseline vs. Cleaned pipeline metrics, deltas, and percentage improvements.
  4. `Descriptive Statistics`: Full parametric statistical summary table.

---

## 🛡️ Anti-Data Leakage Protocol
1. **Split-First Policy**: Datasets are partitioned into Train (80%) and Test (20%) immediately upon ingestion.
2. **Train-Only Parameter Fitting**:
   - Imputation values (means, medians, modes) are computed solely from Train.
   - Outlier Tukey fences and Z-score bounds are derived solely from Train.
   - Scalers (`StandardScaler`, `RobustScaler`, `MinMaxScaler`) are `fit` solely on Train.
   - Categorical Encoders (`TargetEncoder`, `OneHotEncoder`, `OrdinalEncoder`) are `fit` solely on Train.
3. **Test Transformation**: The Test partition is strictly transformed using the fitted state without re-estimating any distribution parameters.

---

## 📁 Repository Structure
```
code/
├── backend/
│   ├── main.py                     # FastAPI application & static mount
│   ├── api/
│   │   ├── routes.py               # REST API endpoints
│   │   └── session.py              # Session state & 80/20 partitioner
│   └── core/
│       ├── analyzer.py             # EDA diagnostics & string-numeric parser
│       ├── recommender.py          # Auto-ML rule engine & justifications
│       ├── pipeline.py             # Leakage-free fit/transform pipeline
│       ├── model_eval.py           # ML benchmark (RF with SimpleImputer fallback)
│       └── excel_generator.py      # OpenPyXL multi-sheet styled audit report
├── frontend/
│   ├── src/
│   │   ├── App.jsx                 # Main layout & dark/light mode toggle
│   │   └── components/
│   │       ├── InfoTooltip.jsx     # Pedagogical (?) info bubbles
│   │       ├── UploadModal.jsx     # Drag-and-drop & sample selector
│   │       ├── TabEDA.jsx          # Ocean Blue EDA dashboard
│   │       ├── TabPreprocessing.jsx# Emerald Green feature cards & live preview
│   │       ├── TabBenchmark.jsx    # Amber Killer Feature benchmark dashboard
│   │       └── TabExport.jsx       # Deep Purple export & Excel downloader
│   ├── tailwind.config.js          # Thematic Tailwind configuration
│   └── vite.config.js              # Vite configuration with API proxy
├── data/
│   ├── bank_fraud.csv              # Primary TP demonstration dataset
│   ├── customer_churn_mixed.csv    # Genericity validation dataset
│   ├── Bank_Fraud_Audit_Report.xlsx# Generated styled Excel report
│   └── Customer_Churn_Audit_Report.xlsx
├── tests/
│   ├── test_bank_fraud.py          # Primary Bank Fraud test suite
│   ├── test_genericity.py          # Genericity test suite
│   └── test_api_endpoints.py       # API integration test suite
└── README.md                       # Comprehensive documentation
```


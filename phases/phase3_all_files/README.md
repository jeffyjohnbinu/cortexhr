# CortexHR | Phase 3: Advanced AI/ML for HR Analytics

**Tasks 11–15 | Resume Intelligence, Fairness Auditing, Attrition Prediction and Explainable HR Recommendations**

Phase 3 extends the CortexHR project with advanced machine learning capabilities for recruitment, employee retention, workforce risk analysis, and fair compensation recommendations.

The phase focuses on practical ML workflows while considering model reliability, fairness, explainability, data leakage, and responsible use of employee data.

---

## 1. Project Overview

CortexHR is an AI-powered HR analytics project designed to demonstrate how machine learning can support data-driven HR decision-making.

Phase 3 builds on the earlier project phases and introduces five advanced tasks:

| Task | Module | Description |
|---|---|---|
| 11 | Resume Ranking | Rank candidates against job descriptions using structured and semantic matching |
| 12 | Fairness Audit | Evaluate recruitment screening for potential bias and fairness issues |
| 13 | Attrition Model V2 | Develop and evaluate an improved employee attrition prediction workflow |
| 14 | Employee Risk Explanations | Explain employee attrition risk using model interpretation techniques |
| 15 | Fair Pay-Band Recommendation | Estimate reasonable salary ranges and evaluate group-level pay differences |

## 2. System Architecture

The following diagram illustrates the overall Phase 3 architecture, from data inputs through processing, task-specific ML modules, outputs, and validation.

```mermaid
flowchart TB
    A["HR and Recruitment Data"] --> B["Data Loading and Validation"]
    B --> C["Preprocessing and Feature Engineering"]

    subgraph TASKS["Phase 3 AI/ML Modules"]
        direction TB
        D["Task 11<br/>Resume Ranking"]
        E["Task 12<br/>Recruitment Fairness Audit"]
        F["Task 13<br/>Attrition Model V2"]
        G["Task 14<br/>Explainable Employee Risk"]
        H["Task 15<br/>Fair Pay-Band Recommendation"]
    end

    C --> D
    C --> E
    C --> F
    F --> G
    C --> H

    D --> I["Ranking Results"]
    E --> J["Fairness Audit Results"]
    F --> K["Attrition Predictions and Model"]
    G --> L["Risk Explanations and SHAP Analysis"]
    H --> M["Salary Estimates and Fairness Analysis"]

    subgraph OUTPUTS["Project Outputs"]
        direction TB
        N["Trained Model Artifacts"]
        O["Evaluation Reports and CSVs"]
        P["Visualizations"]
        Q["Model Metadata and Documentation"]
    end

    K --> N
    M --> N
    I --> O
    J --> O
    K --> O
    L --> O
    M --> O
    O --> P
    N --> Q

    subgraph QUALITY["Validation and Quality Assurance"]
        R["Automated Pytest Suite"]
        S["Data Integrity Checks"]
        T["Fairness and Model Evaluation"]
    end

    D --> R
    E --> T
    F --> R
    G --> R
    H --> T
    B --> S
    N --> R

    style TASKS fill:#e8f1ff,stroke:#4779b8,color:#172b4d
    style OUTPUTS fill:#e9f6ed,stroke:#43865a,color:#173d26
    style QUALITY fill:#fff3df,stroke:#c18a35,color:#513a14
```

### Architecture Components

| Layer | Responsibility |
|---|---|
| Data Input | HR, recruitment, attendance, payroll, resume, and salary datasets |
| Data Processing | Data loading, validation, preprocessing, and feature engineering |
| ML Modules | Five task-specific machine learning and fairness workflows |
| Model Layer | Trained models, metadata, and model artifacts |
| Output Layer | Predictions, evaluation tables, reports, and visualizations |
| Validation | Automated tests, data integrity, model evaluation, and fairness checks |

## 3. Objectives

- Build a resume-ranking system using job requirements and candidate information.
- Evaluate fairness risks in automated recruitment screening.
- Develop an improved employee attrition prediction model.
- Explain model predictions using feature-importance and SHAP-based analysis.
- Recommend salary bands using regression techniques.
- Compare model performance against appropriate baselines.
- Evaluate potential differences in model outcomes across groups.
- Maintain reproducible workflows, automated tests, and documented limitations.

## 4. Technology Stack

**Programming and data processing**
- Python 3.10+
- Pandas
- NumPy
- SciPy

**Machine Learning**
- Scikit-learn
- LightGBM
- Statsmodels

**Model interpretation and visualization**
- SHAP
- Matplotlib

**Development and testing**
- JupyterLab
- Joblib
- Pytest
- Git and GitHub

## 5. Project Structure

```text
phase3_all_files/
│
├── 03_Data/
│   ├── DATA_MANIFEST.csv
│   └── csv/
│
├── 04_Validation_Vault/
│   └── Protected validation data (local only)
│
├── 05_Starter/
│   ├── MODEL_CARD_TEMPLATE.md
│   └── cortexhr_helpers.py
│
├── docs/
│   ├── task11_ranking_api_notes.md
│   ├── task11_summary.md
│   ├── task12_fairness_report.md
│   ├── task13_attrition_v2_report.md
│   ├── task14_risk_report.md
│   └── task15_pay_bands_report.md
│
├── models/
│   ├── attrition-v2/
│   └── payband-v1/
│
├── notebooks/
│   ├── 11_resume_ranking.ipynb
│   ├── 12_fairness_audit.ipynb
│   ├── 13_attrition_v2.ipynb
│   ├── 14_attrition_risk.ipynb
│   └── 15_pay_bands.ipynb
│
├── reports/
│   ├── figures/
│   ├── phase3_checks.txt
│   └── Task 13, 14 and 15 evaluation outputs
│
├── tests/
│   ├── test_attrition_model.py
│   ├── test_attrition_risk.py
│   ├── test_data_files.py
│   ├── test_fairness_audit.py
│   ├── test_pay_model.py
│   └── test_resume_rank.py
│
├── tools/
│   └── make_data_manifest.py
│
├── attrition_model.py
├── attrition_risk.py
├── fairness_audit.py
├── features.py
├── pay_model.py
├── resume_rank.py
├── run_all.py
│
├── requirements.txt
├── requirements-models.txt
└── README.md
```

## 6. Task Implementation Details

### Task 11: Resume Ranking

**Objective:** Develop a candidate-ranking workflow that evaluates resumes against job descriptions.

Key implementation areas:
- Must-have skill matching.
- Nice-to-have skill matching.
- TF-IDF-based text similarity.
- Experience matching.
- Candidate ranking and evaluation.

The ranking score combines four components:

| Component | Weight |
|---|---:|
| Must-have requirements | 45% |
| Nice-to-have requirements | 15% |
| TF-IDF similarity | 25% |
| Experience matching | 15% |

**Deliverables:** `resume_rank.py`, `notebooks/11_resume_ranking.ipynb`, ranking tests, and task documentation.

### Task 12: Recruitment Fairness Audit

**Objective:** Evaluate the fairness of automated candidate-screening outcomes.

Key implementation areas:
- Examine potential differences in screening outcomes across groups.
- Evaluate selection-rate differences.
- Identify possible sources of bias.
- Document fairness limitations and mitigation considerations.
- Avoid using protected attributes as inappropriate ranking inputs.

**Deliverables:** `fairness_audit.py`, `notebooks/12_fairness_audit.ipynb`, fairness tests, and the fairness audit report.

### Task 13: Employee Attrition Model V2

**Objective:** Develop an improved machine learning workflow to predict employee attrition risk.

Key implementation areas:
- Feature preparation and preprocessing.
- Model training and evaluation.
- Leakage prevention.
- Cross-validation and model comparison.
- Calibration and reliability analysis.
- Evaluation of model performance over time.

**Deliverables:** `attrition_model.py`, `features.py`, `notebooks/13_attrition_v2.ipynb`, trained model artifacts, and evaluation reports.

### Task 14: Explainable Employee Risk Analysis

**Objective:** Make employee attrition-risk predictions more interpretable.

Key implementation areas:
- Employee-level risk analysis.
- Feature contribution and importance analysis.
- SHAP-based model interpretation.
- Risk-group analysis.
- Suppression of unsuitable or sensitive explanatory features.
- Documentation of model limitations.

**Deliverables:** `attrition_risk.py`, `notebooks/14_attrition_risk.ipynb`, risk analysis outputs, visualizations, and the Task 14 report.

### Task 15: Fair Pay-Band Recommendation

**Objective:** Estimate reasonable salary recommendations and evaluate potential fairness gaps.

Key implementation areas:
- Regression-based salary estimation.
- Baseline model comparison.
- MAE and R² evaluation.
- Salary recommendation ranges.
- Group-level pay-gap analysis.
- Historical pay-bias evaluation.
- Documentation of limitations when learning from historical compensation data.

**Deliverables:** `pay_model.py`, `notebooks/15_pay_bands.ipynb`, trained model artifacts, fairness evaluation outputs, and the Task 15 report.

## 7. Installation and Setup

### Prerequisites

- Python 3.10 or a compatible Python version.
- Git.
- pip.

### Step 1: Clone the repository

```bash
git clone https://github.com/jeffyjohnbinu/cortexhr.git
cd cortexhr
```

### Step 2: Navigate to Phase 3

```bash
cd phases/phase3_all_files
```

### Step 3: Create a virtual environment

**Windows Command Prompt:**

```cmd
python -m venv .venv
.venv\Scripts\activate
```

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 4: Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The additional model dependency file can also be installed when needed:

```bash
python -m pip install -r requirements-models.txt
```

### Step 5: Run the project workflow

```bash
python run_all.py
```

### Step 6: Explore the notebooks

```bash
jupyter notebook
```

Open the notebooks in the `notebooks/` directory to explore the individual task implementations.

### Step 7: Run the automated tests

```bash
python -m pytest -q
```

## 8. Testing and Verification

The project includes automated tests for the five Phase 3 tasks, covering model behavior, data integrity, fairness analysis, and expected outputs.

**Recorded local verification:**

```text
195 passed
```

The full Phase 3 test suite completed successfully in the local development environment.

The test suite includes:

- Resume-ranking validation.
- Recruitment fairness checks.
- Attrition model validation.
- Employee risk explanation tests.
- Pay-band model validation.
- Data-file and output integrity checks.

For a reproducible setup, install the declared dependencies before running the test suite.

## 9. Model Artifacts and Reports

Trained model artifacts and supporting evaluation outputs are maintained within the project.

Important locations:

- `models/attrition-v2/` – attrition model and metadata.
- `models/payband-v1/` – pay-band model and metadata.
- `reports/figures/` – generated model and fairness visualizations.
- `reports/` – evaluation tables, validation outputs, and supporting results.
- `docs/` – task-specific implementation summaries and reports.

Model artifacts should be loaded using compatible dependency versions. Model performance and fairness reports should be considered alongside their documented assumptions and limitations.

## 10. Data Protection and Responsible AI

HR analytics involves information that can affect people's employment opportunities and financial outcomes. Responsible data handling is therefore an important part of this project.

The following practices are applied:

- Protected validation data is kept separate from the normal project data.
- Environment files and secrets are excluded from version control.
- Protected validation files under `04_Validation_Vault/` are excluded from Git.
- Model evaluation considers potential data leakage.
- Fairness checks are included in recruitment and compensation workflows.
- Model explanations are used to improve transparency.
- Predictions are decision-support outputs, not automatic employment decisions.

The project should not be treated as a production-ready HR decision system without additional validation, governance, privacy review, and human oversight.

## 11. Limitations

- Model performance depends on the quality and representativeness of available data.
- Historical HR data may contain existing biases.
- Text similarity does not guarantee that a candidate is qualified.
- Attrition predictions indicate estimated risk, not certainty about an employee's future behavior.
- SHAP explanations describe model behavior and do not establish causation.
- Salary estimates should not replace transparent compensation policies or human review.
- Fairness metrics can reveal potential disparities but cannot independently establish that a system is fair.

## 12. Learning Outcomes

Through Phase 3, the project demonstrates practical experience in:

- Resume matching and ranking systems.
- Natural language processing and TF-IDF similarity.
- Machine learning model development and evaluation.
- Recruitment fairness and bias auditing.
- Attrition prediction and risk analysis.
- Explainable AI using SHAP.
- Regression-based compensation recommendations.
- Model validation and automated testing.
- Responsible AI practices in HR analytics.

## 13. Repository Information

**GitHub Repository:**  
https://github.com/jeffyjohnbinu/cortexhr

**Branch:** `main`

**Phase Directory:** `phases/phase3_all_files/`

**Phase 3 Commit:** `1765ed7`

**Commit Message:** `Complete Phase 3 tasks 11-15`

---

## 14. Conclusion

Phase 3 completes the advanced AI/ML implementation for CortexHR, covering recruitment intelligence, fairness auditing, employee attrition prediction, explainable risk analysis, and fair pay-band recommendations.

The phase brings together machine learning, data analysis, model interpretation, automated testing, and responsible AI considerations in a single project workflow.

**Phase 3: Tasks 11–15 completed.**

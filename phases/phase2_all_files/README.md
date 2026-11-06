# CortexHR | AI-Powered Workforce Analytics & HR Intelligence

## Project Overview

CortexHR is an AI-powered workforce analytics and HR assistance system developed for **Zenith Nova Technologies, part of Aura Workforce**.

The project combines machine learning, natural language processing, fairness evaluation, explainable AI, and workforce analytics to support recruitment, employee-risk assessment, and compensation recommendations.

Phase 3 extends the earlier workforce analytics foundation with five AI/ML capabilities: intelligent resume ranking, recruitment fairness auditing, improved employee attrition prediction, SHAP-based risk explanations, and fair pay-band recommendations.

The system is designed as a locally runnable AI/ML prototype using the supplied project datasets, validation files, machine-learning models, Jupyter notebooks, and automated tests.

Phase 3 is maintained as a clean, independent project workspace. The Phase 1 feature-engineering pipeline is retained where required for attrition modelling, while Phase 2 anomaly-detection and conversational-assistant implementation files remain separate.

## Project Status

- **Development phase:** Phase 3, Tasks 11–15
- **Project track:** Artificial Intelligence and Machine Learning
- **Completed tasks:** 5 of 5
- **Automated tests:** 195 passed
- **Local verification:** Successfully executed on Windows
- **Notebook workflow:** Tasks 11–15
- **Model evaluation:** Resume ranking, attrition prediction, and pay recommendations evaluated
- **Explainability:** SHAP-based employee attrition-risk explanations implemented
- **Deployment:** Local development and evaluation only
- **Live production deployment:** Not currently deployed

## Features

### 1. AI-Powered Resume Ranking

The resume-ranking module evaluates candidate resumes against job descriptions and generates job-specific candidate rankings.

Implemented capabilities include:

- Resume text preprocessing and normalization.
- Removal of identifying information before candidate scoring.
- Extraction of relevant skills and experience.
- Must-have and nice-to-have skill matching.
- TF-IDF similarity between resumes and job descriptions.
- Experience-fit calculation.
- Job-specific candidate ranking.
- Ranking and classification metric evaluation.

The ranking formula combines four components:

| Component | Weight |
|---|---:|
| Must-have skill coverage | 45% |
| Nice-to-have skill coverage | 15% |
| TF-IDF similarity | 25% |
| Experience fit | 15% |

The system removes or excludes identifying information such as names, email addresses, cities, gender-related terms, college tiers, employer names, and education lines before scoring.

Reported evaluation results:

| Metric | Result |
|---|---:|
| Precision@5 | 0.94 |
| NDCG@5 | 0.98 |
| ROC-AUC | 0.99 |
| Spearman correlation | 0.81 |
| Resume-job pairs | 555 |
| Jobs evaluated | 10 |

These results were obtained using generated practice data. Performance on real-world resumes and job descriptions may differ.

### 2. Resume Screener Fairness Audit

The fairness-audit module evaluates whether protected or unrelated personal attributes influence resume-ranking outcomes.

Implemented capabilities include:

- Counterfactual resume comparisons.
- Twin-resume fairness evaluation.
- Protected-attribute influence checks.
- Comparison of protected and intentionally unprotected scoring configurations.
- Ranking tie detection and handling.
- Evaluation of ranking performance before and after fairness protections.

Reported fairness results:

| Evaluation | Result |
|---|---:|
| Supplied twin comparisons | 250 |
| Counterfactual twin comparisons | 1,850 |
| Score gap in supplied twin comparisons | 0 |
| Score gap in counterfactual comparisons | 0 |
| Precision@5 with protections | 0.94 |
| Precision@5 without protections | 0.94 |

The intentionally unprotected implementation showed a mean score gap of 0.0003 and a maximum gap of 0.008.

A ranking tie issue was also identified. Since 48% of scores were tied, sorting by resume ID could systematically place one twin below another. The `rank_tied` handling was introduced to address this issue.

The audit provides evidence of fairness under the tested conditions. It does not establish that the screening system is free from all forms of bias.

### 3. Employee Attrition Prediction: Model v2

The attrition-model module develops and evaluates an improved employee attrition prediction model.

Implemented capabilities include:

- Reuse of the supplied Phase 1 feature-engineering pipeline.
- Data preprocessing and feature preparation.
- Exclusion of identified data-leakage columns.
- Logistic Regression baseline reproduction.
- LightGBM model training.
- Hyperparameter tuning within cross-validation folds.
- Probability calibration.
- Model comparison and evaluation.
- Model metadata and documentation.

The evaluation uses stratified five-fold cross-validation with shuffling and a random state of 42.

Reported model comparison:

| Model | ROC-AUC |
|---|---:|
| Reproduced Logistic Regression | 0.709 |
| Original reference-sheet Logistic Regression | 0.713 |
| LightGBM | 0.716 ± 0.027 |

Additional evaluation:

- Mean paired-fold improvement: +0.004.
- 95% interval for the paired improvement: -0.020 to +0.028.
- Expected Calibration Error (ECE): 0.013.

The observed LightGBM improvement was not demonstrated conclusively because the paired-fold interval includes zero and the improvement is below the predefined performance threshold.

The original completed Task 3 notebook and configuration were unavailable. Therefore, the random state and reproduced logistic baseline should be treated as provisional rather than an exact reproduction of the original Task 3 experiment.

### 4. Explainable Attrition Risk Scoring

The explainable attrition-risk module uses the trained attrition model and SHAP-based explanations to communicate the factors contributing to individual employee risk scores.

Implemented capabilities include:

- Employee-level attrition-risk scoring.
- Calibrated 12-month attrition probabilities.
- High, Medium, and Low risk categorization.
- Exact SHAP contribution calculations.
- Cross-checking with `shap.TreeExplainer`.
- Grouped feature explanations.
- Plain-English explanation generation.
- Human-review indicators for employee risk records.

Reported scoring results:

| Risk Category | Employees |
|---|---:|
| High | 43 |
| Medium | 86 |
| Low | 301 |
| **Total** | **430** |

The `risk_score_12m` value represents the calibrated probability of leaving within 12 months. It is intended to support prioritization and discussion, not to guarantee that an employee will leave.

The explanation system identifies contributing factors and describes whether they raise or lower predicted risk.

Certain feature groups, including experience, absence and leave, and place and education, are suppressed from employee-facing explanations because they may act as proxies for sensitive characteristics. These groups remain model inputs and require further fairness assessment.

Every generated employee risk record is marked for human review. Model predictions should not independently determine employment decisions.

### 5. Fair Pay-Band Recommendations

The fair-pay module estimates recommended compensation ranges using job-related features and historical offer information.

Implemented capabilities include:

- Compensation data preparation.
- Job-level and role pay-band features.
- Pay-inflation index adjustment.
- Experience-based compensation modelling.
- Linear Regression on log-transformed offered pay.
- Out-of-fold and out-of-time evaluation.
- Comparison against baseline models.
- Evaluation of historical compensation differences.
- Fairness checks across employee groups.
- Recommended salary-range generation.

The selected model uses:

- Role pay band.
- Pay-inflation index.
- Years of experience.
- Job level.

The recommended compensation range is calculated using a lower and upper percentage around the estimated midpoint.

Reported evaluation results:

| Metric | Result |
|---|---:|
| Mean Absolute Error (MAE) | ₹53,473 |
| R² | 0.9824 |
| Role-average baseline MAE | ₹115,413 |
| Typical percentage error | 5.3% |
| Offers within recommended range | 80% |
| Lower recommendation boundary | Midpoint − 10.0% |
| Upper recommendation boundary | Midpoint + 10.6% |

The selected model also showed a small improvement over the inflation-corrected baseline, with an MAE improvement of ₹1,697.

Historical analysis identified a career-break-related pay penalty and a gender pay difference in the historical data. The career-gap feature was excluded from the selected recommendation model to avoid reproducing that historical penalty.

Gender and age information are used for validation checks, not as model-training features.

The recommendations do not automatically correct historical pay inequality. Human review is necessary before applying compensation decisions.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming language | Python 3.12 |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Gradient boosting | LightGBM |
| Natural language processing | TF-IDF, text preprocessing |
| Model explainability | SHAP |
| Statistical evaluation | Statsmodels |
| Data visualization | Matplotlib, Seaborn |
| Development environment | Jupyter Notebook |
| Testing | Pytest |
| Model serialization | Joblib |
| Version control | Git, GitHub |

## Project Architecture

```mermaid
flowchart TD
    A["Source Workbook and Project Data"] --> B["Data Processing and CSV Exports"]

    B --> C["Phase 3 Data Layer"]
    V["Validation Vault<br/>Protected Attributes and Test Data"] --> F["Fairness and Validation Checks"]

    C --> D["Task 11: Resume Ranking"]
    D --> E["Task 12: Resume Screener Fairness Audit"]

    C --> G["Task 13: Attrition Model v2"]
    G --> H["Task 14: SHAP-Based Risk Explanations"]

    C --> I["Task 15: Fair Pay Recommendations"]

    E --> F
    H --> F
    I --> F

    J["Phase 1 Feature Pipeline"] --> G

    F --> K["Evaluation and Automated Tests"]
    K --> L["Model Artifacts and Metadata"]
    K --> M["Reports and Evaluation Outputs"]
    K --> N["Documentation and Evidence"]

    O["run_all.py"] --> P["Notebook Execution"]
    O --> K
    P --> D
    P --> G
    P --> H
    P --> I
```

The architecture represents the logical workflow of the Phase 3 project.

**Data and validation**

- Uses the supplied workforce and recruitment datasets.
- Exports structured CSV files from the source workbook.
- Maintains protected attributes and test-only data in the validation vault.
- Separates validation information from model-training inputs.

**Recruitment intelligence**

- Task 11 ranks resumes against job requirements.
- Task 12 evaluates the resume screener for fairness and ranking consistency.

**Workforce intelligence**

- Task 13 trains and evaluates the attrition prediction model.
- Task 14 generates employee-level risk scores and SHAP explanations.
- Task 15 produces compensation recommendations using job-related features.

**Evaluation and output**

- Executes notebooks and automated tests.
- Evaluates model performance and fairness.
- Saves model artifacts and metadata.
- Generates reports, documentation, and validation evidence.

The diagram describes the project workflow, not a deployed production service or connected live HR platform.

## Running the Project Locally

### Prerequisites

- Python 3.12 recommended for the pinned project environment.
- Git.
- pip.
- Jupyter Notebook dependencies installed through the requirements file.
- Windows, macOS, or Linux environment.

### 1. Clone the repository

```bash
git clone https://github.com/jeffyjohnbinu/cortexhr.git
cd cortexhr
```

Navigate to the Phase 3 project directory:

```bash
cd phases/phase3_all_files
```

### 2. Create a virtual environment

**Windows (Command Prompt):**

```cmd
python -m venv .venv
.venv\Scripts\activate
```

**Windows (PowerShell):**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS/Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Use the pinned dependency versions supplied with the project to maintain consistency when executing notebooks, loading model artifacts, and running tests.

### 4. Verify the environment

Run:

```bash
python --version
```

Check the main machine-learning dependencies:

```bash
python -c "import pandas, numpy, sklearn, lightgbm, shap, statsmodels; print('pandas:', pandas.__version__); print('numpy:', numpy.__version__); print('scikit-learn:', sklearn.__version__); print('LightGBM:', lightgbm.__version__); print('SHAP:', shap.__version__); print('statsmodels:', statsmodels.__version__)"
```

The pinned project stack includes:

| Package | Version |
|---|---:|
| Python | 3.12 |
| Pandas | 2.3.3 |
| NumPy | 2.2.6 |
| Scikit-learn | 1.5.2 |
| LightGBM | 4.7.0 |
| SHAP | 0.54.1 |
| Statsmodels | 0.14.5 |

### 5. Run the complete Phase 3 workflow

From the `phase3_all_files` directory, run:

```bash
python run_all.py
```

The workflow executes the configured Phase 3 notebooks and automated validation.

It covers:

- Task 11: Resume ranking.
- Task 12: Fairness audit.
- Task 13: Attrition model v2.
- Task 14: Explainable attrition risk.
- Task 15: Fair pay recommendations.
- Automated project tests.

The workflow may regenerate notebook outputs and certain report files during execution.

### 6. Run automated tests

Run the complete test suite:

```bash
python -m pytest -q
```

The verified local Windows result was:

```text
195 passed in 25.64s
```

To run individual test modules:

```bash
python -m pytest -q tests/test_resume_rank.py
```

```bash
python -m pytest -q tests/test_fairness_audit.py
```

```bash
python -m pytest -q tests/test_attrition_model.py
```

```bash
python -m pytest -q tests/test_attrition_risk.py
```

```bash
python -m pytest -q tests/test_pay_model.py
```

```bash
python -m pytest -q tests/test_data_files.py
```

**Important:** Execute these commands from the `phase3_all_files` directory containing `requirements.txt`, `run_all.py`, `notebooks/`, and `tests/`.

## Model Evaluation Overview

The Phase 3 implementation includes separate evaluation procedures for recruitment, attrition prediction, explainability, and compensation modelling.

| Task | Evaluation approach | Main result |
|---|---|---|
| Task 11 | Precision@5, NDCG@5, ROC-AUC, Spearman correlation | Precision@5: 0.94 |
| Task 12 | Twin comparisons and counterfactual fairness checks | Zero score gap in tested comparisons |
| Task 13 | Stratified five-fold cross-validation and paired model comparison | LightGBM ROC-AUC: 0.716 ± 0.027 |
| Task 14 | SHAP contribution validation and risk-band analysis | 430 employees scored |
| Task 15 | MAE, R², out-of-time evaluation and group comparisons | MAE: ₹53,473 |

These metrics describe the supplied datasets and evaluation setup. They should not be interpreted as guarantees of performance in a live HR environment.

## Verification and Testing

The project includes automated tests, notebook execution, model evaluation, data validation, and generated reports.

| Component | Verification |
|---|---|
| Resume ranking | Skill matching, scoring, ranking, and evaluation tests |
| Resume fairness | Twin comparisons, counterfactual checks, and tie handling |
| Attrition model | Feature pipeline, leakage checks, cross-validation, and model evaluation |
| SHAP explanations | Contribution calculations, explanation outputs, and risk-band validation |
| Pay recommendations | Compensation predictions, evaluation, and fairness checks |
| Data files | Dataset structure, exported CSV consistency, and validation checks |
| Complete Phase 3 project | 195 automated tests passed |

The final local Windows test run completed successfully with **195 passed in 25.64 seconds**.

## Data Protection and Responsible AI

The project separates model-training data from validation-only protected attributes.

Important data-handling principles include:

- Protected attributes are maintained in the validation vault where specified.
- Gender and age are used for fairness validation, not model training in the pay recommendation workflow.
- Resume identifying information is removed or excluded before candidate scoring.
- The validation vault is not intended to be used as a model-training data source.
- Employee attrition predictions are intended for human review.
- Salary recommendations are decision-support outputs and require human oversight.

Fairness tests provide evidence for the scenarios evaluated. They do not prove that the models are free from all possible forms of bias.

## Limitations

- **Generated recruitment data:** Resume-ranking metrics are based on generated practice data and may not represent real recruitment performance.
- **Fairness coverage:** The fairness audit tests specific attributes and counterfactual scenarios. Additional attributes, datasets, and real-world conditions require evaluation.
- **Attrition data:** The available dataset contains a limited number of employee exits, resulting in uncertainty in model comparisons.
- **Baseline reproducibility:** The original completed Task 3 notebook and configuration were unavailable. The reproduced logistic baseline and fold seed should therefore be treated as provisional.
- **Training overlap:** Some employees in the scoring dataset also appear in the training data. This affects how employee-level predictions should be interpreted.
- **Explainability limitations:** Some feature groups that may act as sensitive proxies remain model inputs even though they are suppressed from explanations.
- **Human review:** SHAP explanations do not establish causation or replace HR investigation.
- **Historical compensation bias:** The pay model does not automatically remove historical inequalities from the source data.
- **Production readiness:** The project is a local prototype and requires additional security, monitoring, integration, and deployment work before production use.

## Future Improvements

- Verify the original Task 3 cross-validation configuration and baseline when the completed source becomes available.
- Expand attrition-model fairness evaluation across relevant employee groups.
- Validate model performance using additional and independently collected datasets.
- Improve resume-ranking evaluation using real-world, appropriately anonymized recruitment data.
- Continue evaluating proxy variables and fairness risks in employee analytics.
- Strengthen SHAP explanation validation and human-review procedures.
- Evaluate salary recommendations against additional compensation datasets and time periods.
- Prepare controlled integration with HR systems and appropriate access controls.
- Introduce production-grade monitoring, audit logging, and model-performance tracking.

## Project Structure

```text
phase3_all_files/
│
├── 03_Data/
│   ├── source workbook
│   ├── DATA_MANIFEST.csv
│   └── csv/
│       └── exported project datasets
│
├── 04_Validation_Vault/
│   └── protected attributes and validation-only data
│
├── 05_Starter/
│   └── helper files and model card template
│
├── notebooks/
│   ├── 11_resume_ranking.ipynb
│   ├── 12_fairness_audit.ipynb
│   ├── 13_attrition_model_v2.ipynb
│   ├── 14_attrition_risk_explanations.ipynb
│   └── 15_fair_pay_recommendations.ipynb
│
├── models/
│   └── attrition-v2/
│       ├── metadata.json
│       └── MODEL_CARD.md
│
├── reports/
│   ├── evaluation outputs
│   ├── validation results
│   ├── fairness reports
│   ├── attrition risk outputs
│   └── model evaluation evidence
│
├── docs/
│   ├── task11_summary.md
│   ├── task11_ranking_api_notes.md
│   ├── task12_fairness_report.md
│   ├── task13_attrition_v2_report.md
│   ├── task14_risk_report.md
│   └── task15_pay_bands_report.md
│
├── tests/
│   ├── test_resume_rank.py
│   ├── test_fairness_audit.py
│   ├── test_attrition_model.py
│   ├── test_attrition_risk.py
│   ├── test_pay_model.py
│   └── test_data_files.py
│
├── resume_rank.py
├── fairness_audit.py
├── features.py
├── attrition_model.py
├── attrition_risk.py
├── pay_model.py
├── run_all.py
├── requirements.txt
└── README.md
```

The exact filenames and generated report contents should be checked against the current repository version.

## Project History

CortexHR was developed through multiple phases.

### Phase 1: Workforce Analytics Foundation (Tasks 1–4)

The initial phase established the workforce analytics foundation through:

- Workforce data auditing.
- Data cleaning and feature engineering.
- Attrition baseline modelling.
- Model evaluation and calibration.
- Employee risk-band analysis.
- Initial workforce analytics preparation.

The Phase 1 implementation is preserved separately in the Git repository.

### Phase 2: Anomaly Detection and HR Assistant (Tasks 5–10)

The second phase extended the system with:

- Attendance anomaly detection.
- Payroll anomaly detection.
- Explainable anomaly results.
- FastAPI service development.
- HR intent classification.
- Conversational HR assistance.
- Session memory and slot filling.
- Role-based access control.
- Mock HR service integration.

Phase 2 is maintained separately from the Phase 3 workspace.

### Phase 3: AI and Workforce Intelligence (Tasks 11–15)

The third phase expanded CortexHR with:

- AI-powered resume ranking.
- Resume screener fairness auditing.
- Improved employee attrition modelling.
- SHAP-based attrition-risk explanations.
- Fair pay-band recommendations.

Phase 3 focuses on responsible AI, model evaluation, explainability, and decision-support capabilities for workforce management.

## Repository

**GitHub:** https://github.com/jeffyjohnbinu/cortexhr

**Current development branch:** `main`

**Phase 3 directory:** `phases/phase3_all_files/`

---

*Developed as part of the CortexHR AI/ML project for Zenith Nova Technologies, part of Aura Workforce. This repository contains a research and development prototype intended for local execution, evaluation, and demonstration. Its predictions and recommendations require appropriate human review before real-world HR use.*

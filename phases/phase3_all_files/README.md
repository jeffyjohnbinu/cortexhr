# CortexHR | Phase 3: Intelligent and Fair Workforce Analytics

## Project Overview

CortexHR is an AI-powered workforce analytics and HR assistance system developed for **Zenith Nova Technologies, part of Aura Workforce**.

Phase 3 extends the earlier CortexHR foundation with advanced machine learning, recruitment intelligence, fairness auditing, explainable employee risk analysis, and fair compensation recommendations.

This phase focuses on five areas:

- Resume ranking and candidate-job matching.
- Fairness auditing for automated recruitment screening.
- Improved employee attrition prediction.
- Explainable employee attrition risk assessments.
- Fair pay-band recommendations using machine learning.

The objective is to demonstrate how AI can support HR decision-making while incorporating transparency, fairness checks, and human oversight.

The Phase 3 implementation uses project datasets and sample data for development and evaluation. Its models are intended for experimentation and demonstration rather than autonomous HR decision-making.

## Project Status

- **Development phase:** Phase 3, Tasks 11–15
- **Completed tasks:** 5
- **Automated tests:** 195 passed in the recorded local verification
- **Development environment:** Python
- **Model evaluation:** Completed using available project datasets
- **API deployment:** No Phase 3 production API deployment
- **Production readiness:** Research and development prototype

## Features

### 1. Resume Ranking and Candidate Matching

Phase 3 introduces an AI-assisted resume ranking system to evaluate candidate suitability against job descriptions.

Implemented capabilities include:

- Resume and job-description text processing.
- Required-skill matching.
- Nice-to-have skill matching.
- TF-IDF-based text similarity.
- Experience-fit scoring.
- Candidate ranking based on a weighted scoring system.
- Protected-information redaction before scoring.
- Evaluation of ranking quality using ranking metrics.

The ranking system uses the following weighted scoring formula:

| Component                 |   Weight |
| ------------------------- | -------: |
| Required skills match     |      45% |
| Nice-to-have skills match |      15% |
| TF-IDF text similarity    |      25% |
| Experience fit            |      15% |
| **Total**                 | **100%** |

Reported evaluation results:

| Metric               | Result |
| -------------------- | -----: |
| Precision\@5         |  0.940 |
| NDCG\@5              |  0.977 |
| Recall\@10           |  0.897 |
| ROC-AUC              |  0.993 |
| Spearman correlation |  0.808 |

The evaluation also included ranking comparisons and checks for consistent scoring across paired candidate profiles.

The ranking system is designed to assist recruiters. It should not independently determine hiring decisions.

### 2. Recruitment Screener Fairness Audit

Automated recruitment systems can produce unequal outcomes when historical patterns or protected characteristics influence candidate assessments.

Task 12 introduces fairness auditing for the resume-ranking workflow.

Implemented capabilities include:

- Candidate-ranking fairness checks.
- Paired-profile or twin testing.
- Detection of ranking differences between otherwise equivalent profiles.
- Evaluation of ranking quality before and after fairness corrections.
- Protected-attribute handling.
- Verification that fairness adjustments do not unnecessarily reduce ranking utility.

The paired-profile testing approach checks whether equivalent candidate profiles receive different scores when protected information changes.

Reported fairness evaluation:

| Metric         | Before correction | After correction |
| -------------- | ----------------: | ---------------: |
| Twin score gap |          0.000323 |         0.000000 |
| Precision\@5   |             0.940 |            0.940 |

These results indicate that the evaluated paired profiles achieved equal scores after the fairness correction while preserving the reported Precision\@5.

Fairness metrics depend on the available sample data and evaluation design. They do not establish that a recruitment system is free from all forms of bias.

### 3. Attrition Prediction Model v2

Task 13 extends the earlier employee attrition modelling workflow with an improved predictive model.

The objective is to estimate employee attrition risk using workforce-related features while comparing the improved model against a baseline.

Implemented capabilities include:

- Workforce data preprocessing.
- Feature engineering and preparation.
- Attrition prediction using machine learning.
- Comparison against a logistic regression baseline.
- Model evaluation using ROC-AUC.
- Model validation and saved model artifacts.
- Reproducible evaluation workflows.

Reported model comparison:

| Model                        | ROC-AUC |
| ---------------------------- | ------: |
| Logistic Regression baseline |   0.709 |
| LightGBM model               |   0.716 |

The LightGBM model achieved a slightly higher ROC-AUC than the logistic regression baseline.

The observed difference should not be interpreted as proof of a statistically significant improvement or guaranteed real-world predictive performance.

Attrition predictions are intended to help HR teams identify workforce patterns for further investigation, not to make automatic employment decisions.

### 4. Explainable Employee Risk Analysis

Task 14 focuses on making employee attrition risk predictions easier to interpret.

Rather than presenting only a risk score, the explanation workflow provides structured information about the factors contributing to an employee's predicted risk.

Implemented capabilities include:

- Employee-level attrition risk assessment.
- High, medium, and low risk categorisation.
- Driver-effect analysis.
- Structured explanation generation.
- Human-readable risk explanations.
- Explanation consistency checks.
- Coverage auditing for contributing factors.

Reported evaluation results:

| Metric                       | Result |
| ---------------------------- | -----: |
| Employees evaluated          |    430 |
| High-risk employees          |     43 |
| Medium-risk employees        |     86 |
| Low-risk employees           |    301 |
| Total generated explanations |  1,290 |
| Driver-effect coverage       |   100% |

The explanation workflow produces three explanations per evaluated employee, accounting for the 1,290 generated explanations.

Risk explanations are intended to help HR professionals understand model outputs. They should not be interpreted as proof of an employee's intentions, performance, or likelihood of resignation.

### 5. Fair Pay-Band Recommendation

Task 15 introduces a machine-learning workflow for recommending sensible salary ranges for roles.

Historical salary data can contain inconsistencies and historical inequalities. A model that reproduces historical salary patterns without evaluation can carry those problems forward.

The pay-band workflow therefore combines salary prediction with model evaluation and group-level fairness checks.

Implemented capabilities include:

- Salary data preparation.
- Regression-based salary prediction.
- Model evaluation using MAE and R².
- Comparison against a baseline.
- Out-of-fold evaluation.
- Out-of-time evaluation.
- Recommended salary-band generation.
- Group-level error and coverage analysis.
- Fairness evaluation and reporting.

Reported evaluation results:

| Metric                    |  Result |
| ------------------------- | ------: |
| Linear regression MAE     | ₹53,473 |
| Linear regression R²      |  0.9824 |
| Out-of-fold band coverage |   80.1% |
| Out-of-time band coverage |   80.7% |

The coverage figures describe how often the evaluated observations fell within the generated recommendation bands under the corresponding evaluation procedures.

The recommendations are decision-support outputs, not mandatory salary decisions. HR professionals should consider role requirements, experience, location, market conditions, and applicable compensation policies.

## Technology Stack

| Category                | Technologies                                    |
| ----------------------- | ----------------------------------------------- |
| Programming language    | Python                                          |
| Data processing         | Pandas, NumPy                                   |
| Machine learning        | Scikit-learn                                    |
| Gradient boosting       | LightGBM                                        |
| Resume matching         | TF-IDF, text similarity                         |
| Recruitment fairness    | Paired-profile testing, fairness metrics        |
| Attrition modelling     | Logistic Regression, LightGBM                   |
| Explainability          | SHAP and structured driver-effect analysis      |
| Salary prediction       | Linear Regression                               |
| Model evaluation        | ROC-AUC, Precision\@K, NDCG, Recall\@K, MAE, R² |
| Development environment | Jupyter Notebook                                |
| Testing                 | Pytest                                          |
| Model serialization     | Joblib                                          |
| Version control         | Git, GitHub                                     |

## Project Architecture

```mermaid
flowchart TD
    A["HR and Workforce Datasets"] --> B["Data Processing and Feature Preparation"]

    B --> C["Resume Ranking"]
    B --> D["Attrition Model v2"]
    B --> E["Pay-Band Prediction"]

    C --> F["Candidate Ranking and Matching"]
    F --> G["Recruitment Fairness Audit"]

    D --> H["Employee Attrition Risk"]
    H --> I["Risk Explanation Generation"]

    E --> J["Salary Prediction"]
    J --> K["Pay-Band Recommendation"]
    K --> L["Group-Level Fairness Evaluation"]

    G --> M["Evaluation Reports"]
    I --> M
    L --> M

    M --> N["Human Review and HR Decision Support"]
```

The Phase 3 architecture consists of three connected intelligence workflows:

**Recruitment intelligence**

- Processes resumes and job descriptions.
- Calculates candidate-job matching scores.
- Produces candidate rankings.
- Audits ranking consistency and fairness.

**Employee attrition intelligence**

- Prepares workforce features.
- Predicts employee attrition risk.
- Categorises risk levels.
- Generates structured explanations for model outputs.

**Compensation intelligence**

- Processes salary-related data.
- Predicts salary values.
- Generates recommended pay bands.
- Evaluates prediction errors and group-level coverage.

The workflows produce model outputs and evaluation evidence intended to support human review.

## Running the Project Locally

### Prerequisites

- Python 3.10 or a compatible Python version.
- Git.
- pip.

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
pip install -r requirements.txt
```

Use the compatible dependency versions specified in the project requirements when loading saved model artifacts.

### 4. Run the Phase 3 workflow

From the Phase 3 project directory, run:

```bash
python run_all.py
```

This executes the configured Phase 3 workflow and its associated validation steps.

### 5. Explore the task notebooks

The project includes notebooks for exploring the individual Phase 3 workflows.

The notebooks cover:

- Resume ranking and candidate matching.
- Recruitment fairness evaluation.
- Attrition model v2.
- Employee risk explanations.
- Fair pay-band recommendations.

Open the notebooks using Jupyter:

```bash
jupyter notebook
```

### 6. Run automated tests

Run the complete test suite from the Phase 3 project directory:

```bash
python -m pytest -q
```

The recorded local verification completed with:

```text
195 passed
```

The test suite covers the implemented Phase 3 task modules and their associated validation logic.

## Task Overview

| Task    | Name                         | Main objective                                                        |
| ------- | ---------------------------- | --------------------------------------------------------------------- |
| Task 11 | Resume Ranking               | Rank candidates based on job requirements and matching criteria       |
| Task 12 | Screener Fairness Audit      | Evaluate and correct ranking differences in paired candidate profiles |
| Task 13 | Attrition Model v2           | Improve and compare employee attrition prediction models              |
| Task 14 | Employee Risk Explanations   | Generate structured explanations for employee attrition risk          |
| Task 15 | Fair Pay-Band Recommendation | Predict salary values and evaluate recommended pay bands              |

## Verification and Testing

Phase 3 includes automated tests, model evaluation outputs, fairness checks, and task-specific reports.

| Component                | Verification                                                          |
| ------------------------ | --------------------------------------------------------------------- |
| Resume ranking           | Precision\@5, NDCG\@5, Recall\@10, ROC-AUC, and Spearman correlation  |
| Candidate fairness       | Paired-profile testing and ranking consistency                        |
| Attrition model v2       | Comparison of LightGBM against logistic regression                    |
| Risk explanations        | Risk categorisation, driver-effect coverage, and explanation auditing |
| Pay-band recommendation  | MAE, R², out-of-fold coverage, and out-of-time coverage               |
| Complete Phase 3 project | 195 automated tests passed in the recorded local verification         |

The reported metrics describe evaluations on the available project datasets. They should not be interpreted as guaranteed performance on new or independently collected workforce data.

## Limitations

- **Dataset limitations:** The models are evaluated using available project and sample datasets. Their performance may differ on larger, independently collected, or real-world HR datasets.
- **Resume ranking:** Candidate scores depend on the quality of job descriptions, resume text, and selected scoring criteria.
- **Recruitment fairness:** Paired-profile testing evaluates specific forms of ranking consistency and does not establish the absence of all recruitment bias.
- **Attrition prediction:** Predictions represent model-estimated patterns and cannot establish why an employee may leave.
- **Risk explanations:** Explanation methods describe model behaviour and should not be treated as causal evidence.
- **Pay-band recommendations:** Historical salary data may contain structural inequalities that cannot be eliminated through regression alone.
- **Model evaluation:** Evaluation results depend on the available data, validation procedures, and selected metrics.
- **Production readiness:** Authentication, persistent storage, monitoring, audit logging, deployment configuration, and integration with enterprise HR systems require further development.
- **API integration:** Phase 3 model workflows are not presented as a deployed production API.

## Future Improvements

- Expand resume ranking evaluation using larger and independently labelled candidate datasets.
- Introduce additional recruitment fairness metrics and broader protected-group evaluations.
- Evaluate attrition models on new workforce datasets and across different validation periods.
- Improve risk explanation quality through additional human review and explanation validation.
- Evaluate salary recommendations against external market benchmarks.
- Expand pay-band fairness analysis across relevant employee groups.
- Integrate Phase 3 intelligence workflows with the existing CortexHR API.
- Introduce production-grade authentication and authorization.
- Add persistent data storage, monitoring, and audit logging.
- Deploy the complete system using a suitable cloud infrastructure.
- Conduct independent validation before using the models in real HR decisions.

## Project Structure

```text
phase3_all_files/
├── 03_Data/
├── 04_Validation_Vault/
├── 05_Starter/
├── docs/
├── models/
├── notebooks/
├── reports/
├── tests/
├── tools/
├── resume_rank.py
├── fairness_audit.py
├── attrition_model.py
├── attrition_risk.py
├── pay_model.py
├── features.py
├── run_all.py
├── requirements.txt
└── README.md
```

The project also includes task-specific model artifacts, evaluation reports, validation outputs, and supporting documentation.

### Phase 3: Intelligence (Tasks 11–15)

The third phase introduced advanced workforce intelligence through:

- Resume ranking and candidate-job matching.
- Recruitment screener fairness auditing.
- Attrition model v2.
- Explainable employee risk analysis.
- Fair pay-band recommendations.
- Model evaluation and fairness verification.

Phase 3 represents the transition from core workforce analytics and conversational HR assistance to more advanced, explainable, and fairness-aware HR decision-support workflows.

## Repository

**GitHub:** [https://github.com/jeffyjohnbinu/cortexhr](https://github.com/jeffyjohnbinu/cortexhr)

**Development branch:** `main`

**Phase 3 Git tag:** `phase-3`


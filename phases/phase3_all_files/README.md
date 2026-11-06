# CortexHR | Phase 3: AI-Powered HR Intelligence

**Phase 3: Days 11–15 | Tasks 11–15**

An AI-powered HR intelligence system combining resume ranking, recruitment fairness auditing, employee attrition prediction, explainable AI, and fair pay-band recommendations.

---

## 1. Project Overview

CortexHR Phase 3 extends the HR intelligence capabilities developed in the earlier phases by introducing AI-driven recruitment and workforce analytics.

This phase focuses on five major capabilities:

1. **AI Resume Ranking:** Automatically evaluates and ranks candidates against job requirements.
2. **Recruitment Fairness Audit:** Examines screening outcomes for potential demographic bias and fairness issues.
3. **Employee Attrition Prediction:** Predicts employee turnover risk using machine learning.
4. **Explainable AI:** Provides interpretable explanations for employee attrition-risk predictions.
5. **Fair Pay-Band Recommendation:** Supports equitable compensation recommendations using structured pay-band analysis.

The objective is to make HR decisions more data-driven, explainable, consistent, and fair.

## 2. System Architecture

The following diagram illustrates the high-level architecture of Phase 3.

```mermaid
flowchart TD
    A["HR Data Sources"] --> B["Data Validation and Preprocessing"]
    B --> C["Feature Engineering"]

    C --> D["AI Resume Ranking"]
    C --> E["Attrition Prediction"]
    C --> F["Compensation Analysis"]

    D --> G["Candidate Ranking"]
    G --> H["Recruitment Fairness Audit"]

    E --> I["Attrition Risk Scores"]
    I --> J["Risk Classification"]
    J --> K["Explainable AI"]

    F --> L["Pay-Band Analysis"]
    L --> M["Fair Pay Recommendations"]

    H --> N["Fairness and Validation Layer"]
    K --> N
    M --> N

    N --> O["HR Intelligence Outputs"]
```

### Architecture Components

| Component | Responsibility |
|---|---|
| Data Validation | Checks input data quality and consistency |
| Feature Engineering | Prepares structured features for machine learning |
| Resume Ranking | Calculates candidate-job matching scores |
| Fairness Audit | Evaluates potential bias in recruitment outcomes |
| Attrition Prediction | Estimates employee turnover risk |
| Explainable AI | Explains important factors behind risk predictions |
| Pay-Band Analysis | Supports fair compensation recommendations |
| Validation Layer | Supports evaluation, fairness checks, and model validation |

## 3. Phase 3 Tasks

### Task 11: AI-Based Resume Ranking

Developed a resume-ranking system to evaluate candidates against job requirements.

**Key capabilities:**
- Must-have skill matching
- Nice-to-have skill matching
- TF-IDF-based textual similarity
- Experience matching
- Weighted candidate scoring
- Ranked candidate output

**Scoring methodology:**

| Component | Weight |
|---|---:|
| Must-have skills | 45% |
| Nice-to-have skills | 15% |
| TF-IDF similarity | 25% |
| Experience | 15% |

### Task 12: Recruitment Fairness Audit

Implemented fairness-focused evaluation of recruitment screening outcomes.

**Key capabilities:**
- Protected-attribute analysis
- Recruitment outcome comparisons
- Fairness and bias evaluation
- Identification of potential disparities
- Fairness-oriented validation

Protected attributes are maintained for fairness evaluation rather than used as candidate-ranking predictors.

### Task 13: Employee Attrition Model V2

Developed an improved machine-learning pipeline for employee attrition-risk prediction.

**Key capabilities:**
- Data preprocessing
- Feature engineering
- Leakage prevention
- Model training and evaluation
- Attrition probability estimation
- Risk classification

### Task 14: Explainable Employee Risk Predictions

Introduced explainability into employee attrition-risk predictions.

**Key capabilities:**
- Model interpretation
- Identification of influential features
- Employee-level risk explanations
- Interpretable outputs to support HR review

### Task 15: Fair Pay-Band Recommendation

Developed a fair-pay recommendation component to support structured compensation decisions.

**Key capabilities:**
- Pay-band evaluation
- Compensation analysis
- Fairness-oriented recommendations
- Structured recommendation outputs

## 4. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.10 |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, LightGBM |
| Explainable AI | SHAP |
| NLP and Text Processing | TF-IDF |
| Model Evaluation | Scikit-learn metrics |
| Testing | Pytest |
| Development | Jupyter Notebook, Git, GitHub |

## 5. Project Structure

```text
phase3_all_files/
│
├── 01_Source_Code/
│
├── 02_Notebooks/
│
├── 03_Data/
│
├── 04_Validation_Vault/
│
├── tests/
│
├── requirements.txt
├── README.md
└── .gitignore
```

Refer to the actual directories and source files in the repository for the complete implementation.

## 6. Installation and Setup

### Prerequisites

- Python 3.10
- Git
- pip

### Step 1: Clone the repository

```bash
git clone https://github.com/jeffyjohnbinu/cortexhr.git
```

### Step 2: Navigate to Phase 3

```bash
cd cortexhr/phases/phase3_all_files
```

### Step 3: Create a virtual environment

**Windows Command Prompt:**

```cmd
python -m venv .venv
.venv\Scripts\activate
```

### Step 4: Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 7. Running the Tests

Run the complete Phase 3 test suite from the Phase 3 directory:

```bash
python -m pytest -q
```

For detailed test output:

```bash
python -m pytest -v
```

To run a particular test file:

```bash
python -m pytest tests/test_resume_rank.py -v
```

A successful test run confirms that the executed test cases passed in the current environment.

## 8. Data Protection and Fairness

CortexHR Phase 3 incorporates data-quality and fairness considerations into its HR analytics workflows.

Important considerations:

- Protected attributes are maintained separately for fairness evaluation.
- Data leakage must be prevented during model training.
- Validation datasets must remain consistent with the intended evaluation process.
- Model predictions should support, not replace, human HR decision-making.
- Compensation recommendations should be reviewed in the context of applicable organizational policies.

Sensitive information and credentials must not be committed to the repository.

## 9. Project Outcomes

Phase 3 delivers five interconnected HR intelligence capabilities:

- Automated resume ranking and candidate matching.
- Recruitment fairness evaluation.
- Machine-learning-based attrition prediction.
- Explainable employee risk assessment.
- Fair pay-band recommendations.

Together, these capabilities provide a foundation for more transparent and responsible AI-assisted HR decision-making.

## 10. Future Scope

Potential future improvements include:

- Integration with HR management systems.
- Interactive HR analytics dashboards.
- Continuous fairness monitoring.
- Model monitoring and performance tracking.
- Automated reporting and decision-support workflows.

---

## Repository

**GitHub:** https://github.com/jeffyjohnbinu/cortexhr

**Project:** CortexHR  
**Phase:** 3  
**Tasks:** 11–15  
**Status:** Completed

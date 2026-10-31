# CortexHR | AI/ML Workforce Analytics

CortexHR is an AI-powered workforce analytics and HR decision-support project developed for **Zenith Nova Technologies, part of Aura Workforce**. It helps HR teams and workforce administrators analyze employee data, identify attendance and payroll anomalies, assess attrition risk, understand potential reasons behind workforce issues, and interact with HR information through an intent-based chatbot. The project combines machine learning, explainable rule-based analysis, REST APIs, and conversational workflows across two development phases.

## Live demo

No public live-demo URL is currently available. CortexHR can be cloned and run locally using the instructions below.

## Features

- **Workforce data auditing:** Identifies data-quality issues, duplicates, invalid values, and potential target leakage.
- **Feature engineering:** Provides reusable preprocessing and feature-generation workflows for workforce analytics.
- **Attrition prediction:** Trains and evaluates machine-learning models to estimate employee attrition risk.
- **Risk-band analysis:** Groups employee predictions into risk categories and evaluates calibration and model performance.
- **Attendance anomaly detection:** Identifies unusual attendance patterns and evaluates anomaly-detection results.
- **Payroll anomaly detection:** Combines validation rules and Isolation Forest to flag unusual payroll records, including duplicate payments, invalid net pay, and payroll calculation inconsistencies.
- **Reason codes and financial impact:** Provides explanations for detected issues and estimates potential money at risk.
- **REST API:** Exposes attendance and payroll anomaly functionality through FastAPI endpoints, with input validation and batch-processing support.
- **HR intent classification:** Uses TF-IDF and Logistic Regression to classify HR-related messages across 33 intents, with a confidence-based fallback.
- **Conversational HR assistant:** Supports intent-based responses, slot extraction, follow-up questions, in-process session memory, role-based permissions, and restricted-response handling.
- **Automated validation:** Includes unit tests, API tests, evaluation reports, and conversation and permission test evidence.

## Tech stack

- **Language:** Python 3.10
- **Data processing:** Pandas, NumPy
- **Machine learning:** Scikit-learn, Isolation Forest, Logistic Regression
- **NLP:** TF-IDF, text preprocessing, intent classification
- **API development:** FastAPI, Pydantic
- **Development:** Jupyter Notebook
- **Testing:** Pytest, FastAPI TestClient
- **Version control:** Git and GitHub

## Run it locally

1. Clone the repository:

   ```bash
   git clone https://github.com/jeffyjohnbinu/cortexhr.git
   cd cortexhr
   ```

2. Create and activate a virtual environment.

   **Windows (CMD):**

   ```cmd
   python -m venv .venv
   .venv\Scripts\activate
   ```

   **macOS/Linux:**

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install the Phase 1 dependencies:

   ```bash
   cd phases/phase1_all_files
   python -m pip install -r requirements.txt
   ```

4. Run the Phase 1 tests and validation workflow:

   ```bash
   python -m pytest -v tests/
   python run_all.py
   ```

5. Move to the Phase 2 project directory:

   ```bash
   cd ../phase2_all_files
   ```

6. Install the Phase 2 dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

7. Run the Phase 2 automated tests:

   ```bash
   python -m pytest -q
   ```

8. Refer to the phase-specific documentation and API instructions for running individual workflows and the FastAPI service.

**Note:** Keep environment variables and credentials in a local `.env` file. Do not commit secrets to Git.

## Architecture

```mermaid
flowchart TD
    A[Workforce Data] --> B[Data Audit and Validation]
    B --> C[Preprocessing and Feature Engineering]

    C --> D[Attrition Prediction]
    C --> E[Attendance Anomaly Detection]
    C --> F[Payroll Anomaly Detection]

    D --> G[Risk Bands and Model Evaluation]
    E --> H[Anomaly Explanations and Reports]
    F --> H
    F --> I[Reason Codes and Money at Risk]

    H --> J[FastAPI Service]
    I --> J

    K[HR User Message] --> L[TF-IDF and Intent Classifier]
    L --> M[Confidence and Fallback Handling]
    M --> N[Conversation and Session Management]
    N --> O[Role-Based Permission Checks]
    O --> P[HR Assistant Response]

    J --> Q[Reports and HR Decision Support]
    P --> Q
```

The architecture combines two main workflows: workforce analytics and conversational HR support. The analytics workflow processes workforce data, produces predictions and anomaly flags, and exposes selected functionality through APIs. The conversational workflow classifies HR messages, manages conversation context, and applies permission checks before returning responses.

## How I verified it works

The project was verified using automated tests, evaluation reports, API checks, and conversation-level validation.

**Phase 1: Workforce analytics**
- Audited workforce data and identified potential data leakage.
- Built reusable preprocessing and feature-engineering workflows.
- Compared attrition prediction models and evaluated classification performance.
- Generated calibration, lift, and risk-band reports.
- Evaluated attendance anomaly detection and produced supporting reports.

**Phase 2: Core development**
- **Payroll anomaly detection:** Evaluated rule-based and Isolation Forest approaches. The combined approach achieved 35.2% precision and 81% recall on the evaluated dataset.
- **Reason codes:** Generated explanations for detected workforce issues and estimated potential financial exposure.
- **FastAPI service:** Tested attendance and payroll API functionality, input validation, error handling, and batch support.
- **HR intent classifier:** Trained on 858 messages across 33 intents, achieving 80.3% accuracy and 0.798 macro F1 on the evaluation set.
- **Conversational assistant:** Validated dialogue flows, slot extraction, follow-ups, session handling, and role-based access restrictions.

**Automated verification evidence**
- Full Phase 2 test suite: **208 passed, 1 warning**.
- Dedicated API tests: **55 passed**.
- Conversation validation: **28 of 28 dialogues passed**.
- Permission matrix validation: **57 of 57 checks passed**.
- Deterministic response check: identical inputs produced identical replies in the validation run.

Supporting evidence is available in the phase-specific `tests/`, `reports/`, and `docs/` directories.

## Limitations and what I would do next

- **Model generalization:** Evaluate models on larger and more representative workforce datasets from different organizations.
- **Anomaly detection:** Further tune thresholds and investigate false positives and missed anomalies, particularly for different payroll and attendance patterns.
- **Explainability:** Improve the explanations behind attrition predictions, anomaly flags, and financial-risk estimates.
- **Persistent conversation storage:** Replace in-process session memory with persistent storage so conversation context can survive service restarts.
- **HR integrations:** Replace mock HR operations with authorized integrations to real HR and payroll systems.
- **Production deployment:** Deploy the API and chatbot with production-grade authentication, monitoring, logging, and operational controls.
- **Chatbot coverage:** Expand the intent dataset and improve handling of ambiguous or previously unseen HR questions.
- **Human oversight:** Keep predictions and anomaly flags as decision-support signals for HR review rather than automated employment decisions.

---

**Project:** CortexHR  
**Organization:** Zenith Nova Technologies, part of Aura Workforce  
**Track:** AI/ML  
**Development:** Phase 1 and Phase 2  
**Repository:** https://github.com/jeffyjohnbinu/cortexhr  
**Git branch:** `main`  
**Git tag:** `phase-1`

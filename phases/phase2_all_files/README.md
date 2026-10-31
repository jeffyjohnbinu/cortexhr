# CortexHR | AI-Powered Workforce Analytics & HR Assistant

## Project Overview

CortexHR is an AI-powered workforce analytics and HR assistance project developed for **Zenith Nova Technologies, part of Aura Workforce**. It helps HR teams identify unusual attendance and payroll patterns, understand flagged records through explainable reason codes, and interact with an HR chatbot that supports employee queries, conversational memory, slot filling, and role-based access control. The project combines machine learning, anomaly detection, natural language processing, and API-based services to support more efficient and transparent HR operations.

## Live Demo

**Status:** Not currently deployed.

The API can be run locally, with interactive documentation available at `http://localhost:8000/docs`.

## Features

### 1. Attendance Anomaly Detection
- Detects unusual attendance patterns.
- Uses rule-based and machine-learning approaches.
- Produces flagged records for further review.

### 2. Payroll Anomaly Detection
- Identifies suspicious payroll records and unusual payment patterns.
- Checks conditions such as negative net pay, duplicate payments, and payroll inconsistencies.
- Combines rule-based checks with Isolation Forest anomaly detection.

### 3. Explainable Anomaly Results
- Generates reason codes for detected anomalies.
- Provides structured explanations for flagged records.
- Includes a reason catalogue and financial exposure estimates.

### 4. Anomaly Detection API
- Built using FastAPI.
- Provides attendance and payroll anomaly endpoints.
- Supports batch payroll analysis.
- Includes request validation and interactive API documentation.

### 5. HR Intent Classification and Chatbot
- Classifies employee messages into HR-related intents.
- Uses TF-IDF and Logistic Regression.
- Supports FAQ-based responses through `/v1/chat`.
- Includes confidence-based fallback handling.

### 6. Conversational Memory and Access Control
- Supports conversation context and follow-up questions.
- Extracts relevant information through slot filling.
- Applies role-based permissions to employee requests.
- Uses mock HR services for demonstration and testing.

## Tech Stack

| Category | Technologies |
|---|---|
| Language | Python 3.10 |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn, Isolation Forest, Logistic Regression |
| NLP | TF-IDF, intent classification |
| API development | FastAPI, Pydantic, Uvicorn |
| Development | Jupyter Notebook |
| Testing | Pytest, FastAPI TestClient |
| Model storage | Joblib |
| Version control | Git, GitHub |

## Run It Locally

### Prerequisites
- Python 3.10 or compatible Python version
- Git
- pip

### 1. Clone the repository

```bash
git clone https://github.com/jeffyjohnbinu/cortexhr.git
cd cortexhr
```

### 2. Create and activate a virtual environment

**Windows:**
```powershell
python -m venv .venv
.venv\Scripts\activate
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

### 4. Run the Phase 2 workflow

```bash
python run_all.py
```

This runs the Phase 2 notebooks, exports the models, executes the test suite, and generates `reports/phase2_checks.txt`.

### 5. Prepare the models

On a new machine, run:

```bash
python export_models.py
```

Run this before starting the API and whenever the relevant pandas, NumPy, or scikit-learn versions change. It trains/exports the detectors and intent classifier into the `models/` directory using the local environment.

### 6. Start the API

```bash
uvicorn api.app.main:app --port 8000
```

Open the interactive API documentation:

`http://localhost:8000/docs`

Check API health:

```bash
curl http://localhost:8000/v1/health
```

### 7. Run the tests

```bash
python -m pytest -q
```

For chatbot-specific tests:

```bash
python -m pytest -q tests/test_nlu.py
```

For Task 10 dialogue tests:

```bash
python -m pytest -q tests/test_dialogue.py
```

**Note:** Run commands from the Phase 2 project directory containing `requirements.txt`, `run_all.py`, and `export_models.py`.

## Architecture

```mermaid
flowchart TD
    A["CortexHR Workforce Data"] --> B["Data Processing and Feature Preparation"]

    B --> C["Task 5: Attendance Anomaly Detection"]
    B --> D["Task 6: Payroll Anomaly Detection"]

    C --> E["Task 7: Explainable Anomaly Results"]
    D --> E

    E --> F["Reason Codes and Financial Exposure"]
    F --> G["Task 8: FastAPI Anomaly Service"]

    H["Employee HR Messages"] --> I["Task 9: Intent Classification"]
    I --> J["Task 10: Dialogue Management and Slot Filling"]

    K["Conversation Memory"] <--> J
    L["Role-Based Permissions"] <--> J
    M["Mock HR Services"] <--> J

    G --> N["CortexHR API Layer"]
    J --> N

    N --> O["HR Teams and Employees"]
    O --> P["Anomaly Results and HR Assistant Responses"]
```

The architecture combines two core workflows under one CortexHR system:

- **Workforce analytics:** Detects attendance and payroll anomalies, generates explanations, and exposes results through the FastAPI service.
- **Conversational HR assistance:** Classifies employee queries, manages dialogue context, applies access permissions, and interacts with mock HR services.

Both workflows are exposed through the CortexHR API layer.

## How I Verified It Works

The project includes automated tests, model evaluation reports, API checks, and generated conversation examples.

| Component | Verification |
|---|---|
| Task 5: Attendance detection | Automated anomaly detection tests |
| Task 6: Payroll detection | Rule-based and Isolation Forest evaluation |
| Task 7: Explainable results | Reason-code and anomaly-result tests |
| Task 8: API | FastAPI endpoint and validation tests |
| Task 9: HR intent classifier | 858 training messages across 33 intents; 80.3% accuracy and 0.798 macro F1 reported |
| Task 10: Dialogue system | Dialogue, memory, slot-filling, and permission tests are included; final local verification pending |

Additional verification reports and test evidence are available in the `docs/`, `reports/`, and `tests/` directories.

## Limitations and Future Improvements

- **Data generalization:** Models are developed and evaluated using the available project datasets. Performance on larger, real-world HR datasets may differ.
- **Anomaly detection:** Some legitimate attendance or payroll variations may be flagged. Human review is necessary before taking action.
- **Explainability:** Reason codes improve transparency, but complex anomaly patterns may require additional investigation.
- **Chatbot coverage:** Intent classification is limited to the available training data and HR FAQ categories.
- **Conversation memory:** Current session memory is in-process and is not designed for persistent multi-user production deployment.
- **Mock HR services:** HR operations use mock services for demonstration and testing rather than live enterprise integrations.
- **Production readiness:** Authentication, persistent storage, monitoring, audit logging, security hardening, and deployment configuration require further work.

### Future Improvements
- Integrate with real HR management systems.
- Add persistent conversation storage.
- Improve anomaly detection using larger and more diverse datasets.
- Expand HR chatbot intents and FAQ coverage.
- Strengthen authentication, monitoring, and production deployment.
- Add more comprehensive model monitoring and explainability.

## Project Structure

```text
cortexhr/
├── 03_Data/
│   └── csv/
├── 04_Validation_Vault/
├── 05_Starter/
├── api/
│   ├── app/
│   └── examples/
├── docs/
├── models/
├── notebooks/
├── reports/
├── tests/
├── anomaly.py
├── payroll_anomaly.py
├── anomaly_results.py
├── nlu.py
├── slots.py
├── hr_client.py
├── dialogue.py
├── export_models.py
├── run_all.py
└── requirements.txt
```

## Project History

The earlier **Phase 1 (Tasks 1–4)** covered workforce data auditing, feature engineering, attrition baselines, and attrition risk bands.

That work is no longer part of the current Phase 2 working folder. It is preserved in Git history under the tag:

```bash
git checkout phase-1
```

The current working project focuses on **Phase 2 (Tasks 5–10): attendance and payroll anomaly detection, explainability, API development, HR intent classification, and conversational HR assistance.**

---

**Project:** CortexHR  
**Organization:** Zenith Nova Technologies, part of Aura Workforce  
**Developer:** Jeffy John Binu  
**Repository:** https://github.com/jeffyjohnbinu/cortexhr  
**Current Development Track:** Phase 2, Tasks 5–10  
**Version Control:** Git / GitHub

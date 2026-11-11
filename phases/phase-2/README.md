# CortexHR | AI-Powered Workforce Analytics & HR Assistant

## Project Overview

CortexHR is an AI-powered workforce analytics and HR assistance system developed for **Zenith Nova Technologies, part of Aura Workforce**.

The project combines machine learning, anomaly detection, natural language processing, and conversational AI to help HR teams identify unusual attendance and payroll patterns, understand flagged records, and support employee HR queries.

Phase 2 extends the earlier workforce analytics foundation with attendance and payroll anomaly detection, explainable results, REST API development, an HR intent classifier, and a conversational assistant with session memory, slot filling, and role-based access control.

The system is designed as a locally runnable prototype using project datasets and mock HR services.

## Project Status

- **Development phase:** Phase 2, Tasks 5–10
- **API deployment:** Local development only
- **Automated tests:** 263 passed, 1 non-blocking warning
- **Full pipeline:** All configured notebooks and model export completed successfully
- **Live production deployment:** Not currently deployed

## Features

### 1. Attendance Anomaly Detection

- Identifies unusual attendance patterns using rule-based and machine-learning approaches.
- Detects potentially inconsistent or suspicious attendance records.
- Produces anomaly scores and flags for further review.

### 2. Payroll Anomaly Detection

- Identifies unusual payroll records and payment inconsistencies.
- Uses rule-based checks for known payroll problems.
- Combines deterministic rules with Isolation Forest anomaly detection.
- Supports identification of negative net pay, duplicate records, and other suspicious payroll patterns.

### 3. Explainable Anomaly Results

- Generates structured reason codes for detected anomalies.
- Provides explanations associated with flagged records.
- Maintains a reason catalogue for consistent interpretation.
- Includes financial exposure estimates to help prioritize HR review.

Anomaly scores and flags are intended to support human investigation, not automatically determine employee actions.

### 4. FastAPI Anomaly Service

- Built using FastAPI and Pydantic.
- Provides attendance and payroll anomaly endpoints.
- Supports batch analysis.
- Validates incoming request data.
- Includes interactive API documentation through Swagger UI.
- Loads trained models for API inference.

### 5. HR Intent Classification

- Classifies employee messages into HR-related intents.
- Uses TF-IDF feature extraction and Logistic Regression.
- Trained using 858 messages across 33 intents.
- Uses confidence-based fallback handling.
- Provides FAQ-based responses through the `/v1/chat` endpoint.

Reported evaluation metrics:

| Metric | Result |
|---|---:|
| Accuracy | 80.3% |
| Macro F1-score | 0.798 |
| Training messages | 858 |
| Intent categories | 33 |

These metrics describe the classifier evaluation and should not be interpreted as a guarantee of real-world chatbot response accuracy.

### 6. Conversational HR Assistant

The dialogue system extends intent classification with conversational context and controlled HR interactions.

Implemented capabilities include:

- Session-based conversational memory.
- Follow-up question handling.
- Slot filling to collect missing information.
- Context-aware dialogue management.
- Integration with mock HR services.
- Role-based access control.
- Permission checks for restricted HR information.
- Fallback responses when a request cannot be confidently handled.
- Controlled retrieval of employee-specific HR information.

The system is designed to demonstrate controlled HR conversations rather than unrestricted access to employee information.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming language | Python 3.10 |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Anomaly detection | Isolation Forest, rule-based detection |
| NLP | TF-IDF, Logistic Regression |
| API development | FastAPI, Pydantic, Uvicorn |
| Development environment | Jupyter Notebook |
| Testing | Pytest, FastAPI TestClient |
| Model serialization | Joblib |
| Version control | Git, GitHub |

## Project Architecture

```mermaid
flowchart TD
    A["Workforce Data"] --> B["Data Processing and Feature Preparation"]

    B --> C["Attendance Anomaly Detection"]
    B --> D["Payroll Anomaly Detection"]

    C --> E["Explainable Anomaly Results"]
    D --> E

    E --> F["Reason Codes and Financial Exposure"]
    F --> G["FastAPI Anomaly Endpoints"]

    H["Employee HR Messages"] --> I["TF-IDF Intent Classification"]
    I --> J["Dialogue Management"]

    K["Session Memory"] <--> J
    L["Slot Filling"] <--> J
    M["Role-Based Access Control"] <--> J
    N["Mock HR Services"] <--> J

    G --> O["CortexHR API Layer"]
    J --> O

    O --> P["HR Teams and Employees"]
```

The architecture consists of two connected workflows:

**Workforce analytics**

- Processes attendance and payroll data.
- Detects unusual records.
- Generates reason codes and financial exposure estimates.
- Exposes analysis through FastAPI endpoints.

**Conversational HR assistance**

- Classifies employee messages.
- Manages dialogue context and follow-up questions.
- Collects missing information through slot filling.
- Enforces role-based permissions.
- Uses mock HR services to demonstrate HR interactions.

Both workflows are accessible through the CortexHR API layer.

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

Navigate to the Phase 2 project directory:

```bash
cd phases/phase2_all_files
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

### 4. Run the Phase 2 workflow

```bash
python run_all.py
```

This runs the configured Phase 2 workflow and generates validation evidence, including the `reports/phase2_checks.txt` file.

### 5. Export or regenerate models

If model artifacts need to be regenerated in a new environment, run:

```bash
python export_models.py
```

This exports the trained anomaly detection and intent classification models into the `models/` directory.

Use compatible dependency versions when regenerating or loading saved models.

### 6. Start and verify the CortexHR API

Start the API from the `phase2_all_files` project directory:

```bash
python -m uvicorn api.app.main:app --host 127.0.0.1 --port 8000
```

Wait until the terminal displays a message similar to:

```text
Uvicorn running on http://127.0.0.1:8000
```

Keep this terminal window open while the API is running.

#### Open the API documentation

Open the following address in your web browser:

http://127.0.0.1:8000/docs

The Swagger UI provides interactive API documentation and allows you to inspect and test the available endpoints.

#### Check API health

Open a second Command Prompt or terminal window. Do not stop the running API server.

Run:

```cmd
curl http://127.0.0.1:8000/v1/health
```

A successful response should contain:

```json
{
  "status": "ok",
  "service": "cortexhr",
  "models": {
    "attendance": "iforest-rules-attendance-1.0",
    "payroll": "iforest-rules-payroll-1.0",
    "chat": "tfidf-lr-intent-1.0"
  },
  "max_batch_rows": 1000
}
```

The response confirms that the API is running and reports the loaded model identifiers and maximum batch size.

### 7. Start the Mock HR Service (Required for Task 10)

The conversational HR assistant uses a separate Mock HR Service to retrieve employee-specific information, including:

- Employee details.
- Leave balances.
- Leave requests.
- Payslips.
- Attendance summaries.
- Holiday information.

**Both the CortexHR API and Mock HR Service must be running simultaneously for employee-specific chatbot interactions.**

#### Start the Mock HR Service

Keep the CortexHR API running in its first terminal.

Open another terminal window from the `phase2_all_files` project directory.

Activate the existing virtual environment:

```cmd
.venv\Scripts\activate
```

Navigate to the mock service directory:

```cmd
cd 05_Starter\mock_services
```

Start the service:

```cmd
python -m uvicorn mock_server:app --host 127.0.0.1 --port 9000
```

Wait until the terminal displays:

```text
Uvicorn running on http://127.0.0.1:9000
```

Keep this terminal open while testing chatbot interactions.

#### Verify the Mock HR Service

Open another terminal window and run:

```cmd
curl -H "X-Demo-User: EMP-0002" http://127.0.0.1:9000/api/v1/leave/balance
```

A successful response should contain employee leave information, including:

- Employee ID.
- Casual leave entitlement and balance.
- Sick leave entitlement and balance.
- Earned leave balance.
- Pending leave days.

Use a valid employee ID from:

`05_Starter/mock_services/mock_data/demo_users.csv`

The mock service uses demo employee records and does not connect to a real HR database.

#### Service Addresses

| Service | Address |
|---|---|
| CortexHR API | `http://127.0.0.1:8000` |
| Mock HR Service | `http://127.0.0.1:9000` |
| Swagger API Documentation | `http://127.0.0.1:8000/docs` |
| CortexHR Health Check | `http://127.0.0.1:8000/v1/health` |

**Important troubleshooting note:**

If employee-specific chatbot requests return a `service_error`, check that:

1. The CortexHR API is running on port `8000`.
2. The Mock HR Service is running on port `9000`.
3. Both services remain active while testing.
4. The employee ID is valid in the mock employee data.
5. The configured mock-service connection is accessible from the CortexHR API.

If the Mock HR Service is unavailable, employee-specific HR lookups may fail even when the intent classifier correctly identifies the user's request.

### 8. Test the HR Chatbot

Once both services are running, open:

http://127.0.0.1:8000/docs

Find the `POST /v1/chat` endpoint.

An example employee request is:

```json
{
  "message": "How many leave days do I have remaining?",
  "session_id": "phase2-hr-conversation-01",
  "user_role": "EMPLOYEE",
  "employee_id": "EMP-0002"
}
```

Use an employee ID available in the mock HR data.

A successful response may look like:

```json
{
  "intent": "leave_balance",
  "reply": "You have 12 CL, 12 SL and 30 EL days left.",
  "slots": {},
  "confidence": 0.921,
  "source": "service",
  "fallback": false,
  "model_version": "tfidf-lr-intent-1.0",
  "awaiting": null,
  "follow_up": false
}
```

The response demonstrates intent recognition and retrieval of employee-specific information from the mock HR service.

The chatbot also supports confidence-based fallback and permission checks for restricted information.

### 9. Run automated tests

Run the complete test suite from the `phase2_all_files` directory:

```bash
python -m pytest -q
```

Run specific test modules:

```bash
python -m pytest -q tests/test_api.py
```

```bash
python -m pytest -q tests/test_nlu.py
```

```bash
python -m pytest -q tests/test_dialogue.py
```

**Important:** Run the commands from the `phase2_all_files` directory containing `requirements.txt`, `run_all.py`, and `export_models.py`.

## API Overview

The application exposes endpoints for health checks, anomaly detection, and conversational HR assistance.

| Endpoint | Method | Purpose |
|---|---|---|
| `/v1/health` | GET | API health check |
| `/v1/anomaly/attendance` | POST | Attendance anomaly analysis |
| `/v1/anomaly/payroll` | POST | Payroll anomaly analysis |
| `/v1/anomaly/attendance/batch` | POST | Batch attendance analysis |
| `/v1/anomaly/payroll/batch` | POST | Batch payroll analysis |
| `/v1/attrition/risk/{employee_id}` | GET | Employee attrition risk lookup |
| `/v1/chat` | POST | HR chatbot interaction |

Interactive request and response schemas are available through `/docs`.

The API uses request validation and returns appropriate validation errors for invalid input.

## Verification and Testing

The project includes automated tests, model evaluation outputs, API checks, and dialogue validation evidence.

| Component | Verification |
|---|---|
| Attendance anomaly detection | Automated anomaly detection tests and evaluation reports |
| Payroll anomaly detection | Rule-based and Isolation Forest evaluation |
| Explainable anomaly results | Reason-code and anomaly-result tests |
| FastAPI service | Endpoint, request validation, and batch processing tests |
| HR intent classifier | Evaluation using 858 training messages across 33 intents |
| Dialogue management | Session memory, follow-up handling, and slot-filling tests |
| Access control | Role-based permission and restricted-information tests |
| Complete project | 263 automated tests passed, 1 non-blocking warning in the recorded local verification |
| Mock HR integration | Successful employee-specific leave-balance lookup through the chatbot |

### Chatbot Evaluation

The intent classifier's reported evaluation results are:

| Metric | Result |
|---|---:|
| Accuracy | 80.3% |
| Macro F1-score | 0.798 |
| Training messages | 858 |
| Intent categories | 33 |

The chatbot was also tested with the Mock HR Service. A successful employee leave-balance request returned:

- Intent: `leave_balance`
- Confidence: `0.921`
- Source: `service`
- Fallback: `false`
- Retrieved leave balances: 12 CL, 12 SL and 30 EL days.

The dialogue system also includes recorded conversation examples and permission-validation evidence.

Additional evidence is available in the `docs/`, `reports/`, and `tests/` directories.

## Limitations

- **Dataset limitations:** Model performance is based on the available project datasets and may differ on larger or real-world HR datasets.
- **Anomaly detection:** Legitimate attendance and payroll variations can be flagged. Human review is necessary before taking action.
- **Explainability:** Reason codes provide structured explanations, but complex cases may require further investigation.
- **Chatbot coverage:** Intent classification is limited to the available training data and HR FAQ categories.
- **Session memory:** Conversation memory is session-based and stored in process; it is not designed for persistent production deployment.
- **Mock integrations:** HR operations use mock services rather than live enterprise HR systems.
- **Production readiness:** Authentication, persistent storage, monitoring, audit logging, security hardening, and deployment configuration require additional work.

## Future Improvements

- Integrate with real HR management systems.
- Add persistent conversation storage.
- Expand HR intent coverage and FAQ knowledge.
- Improve anomaly detection with larger and more diverse datasets.
- Introduce production-grade authentication and authorization.
- Add monitoring, audit logging, and model performance tracking.
- Deploy the API using a suitable cloud platform.
- Evaluate model performance on new and independently collected data.

## Project Structure

```text
phase2_all_files/
├── 03_Data/
│   └── csv/
├── 04_Validation_Vault/
├── 05_Starter/
│   └── mock_services/
│       ├── mock_data/
│       └── mock_server.py
├── api/
│   ├── app/
│   └── examples/
├── docs/
├── models/
├── notebooks/
├── reports/
├── tests/
├── tools/
├── anomaly.py
├── anomaly_results.py
├── payroll_anomaly.py
├── nlu.py
├── slots.py
├── dialogue.py
├── hr_client.py
├── export_models.py
├── run_all.py
├── requirements.txt
└── README.md
```

## Project History

CortexHR was developed in two phases.

### Phase 1: Foundation (Tasks 1–4)

The first phase focused on:

- Workforce data auditing.
- Feature engineering and data preparation.
- Attrition modelling and baseline comparisons.
- Model evaluation and calibration.
- Risk-band analysis.
- Attendance anomaly detection foundations.

The Phase 1 work is preserved in the Git repository under the `phase-1` tag.

To inspect the Phase 1 version:

```bash
git checkout phase-1
```

To return to the latest Phase 2 branch:

```bash
git checkout main
```

### Phase 2: Core Development (Tasks 5–10)

The second phase extended the project with:

- Attendance anomaly detection.
- Payroll anomaly detection.
- Explainable anomaly results and reason catalogues.
- FastAPI service development.
- HR intent classification.
- Conversational HR assistant development.
- Session memory and slot filling.
- Role-based access control.
- Mock HR service integration.
- Automated testing and model export.

Phase 2 represents the transition from the initial workforce analytics foundation to an integrated analytics and conversational HR prototype.

## Repository

**GitHub:** https://github.com/jeffyjohnbinu/cortexhr

**Current development branch:** `main`

**Phase 2 Git tag:** `phase-2`

---

*Developed as part of the CortexHR AI/ML project. This repository contains a prototype intended for development, evaluation, and demonstration purposes.*

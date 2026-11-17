# CortexHR | AI-Powered Workforce Analytics & HR Assistant

## Project Overview

CortexHR is an AI-powered workforce analytics and HR assistance system developed for **Zenith Nova Technologies, part of Aura Workforce**.

The project combines machine learning, anomaly detection, natural language processing, predictive analytics, and conversational AI to help HR teams identify unusual workforce patterns, assess employee attrition risk, rank resumes, recommend salary ranges, forecast workforce changes, and support employee HR queries.

Phase 4 extends the earlier CortexHR foundation by integrating the existing workforce intelligence capabilities into one unified, versioned FastAPI service.

The unified API brings together attendance and payroll anomaly detection, attrition prediction, conversational HR assistance, resume ranking, pay recommendations, and workforce forecasting.

The system is designed as a locally runnable prototype using project datasets, saved model artifacts, and mock HR services.

## Project Status

- **Development phase:** Phase 4, Task 17
- **Project objective:** Unified CortexHR API Advanced
- **API deployment:** Local development and verification completed
- **Python version:** 3.12.7
- **Automated tests:** 549 passed, 1 skipped, 21 warnings
- **Full workflow:** Forecast notebook and automated test suite completed successfully
- **API smoke tests:** 11 of 11 checks passed
- **Loaded models:** 7
- **Live production deployment:** Not yet deployed

## Features

### 1. Attendance Anomaly Detection

- Identifies unusual attendance patterns using rule-based and machine-learning approaches.
- Detects potentially inconsistent or suspicious attendance records.
- Produces anomaly flags and structured results.
- Supports individual and batch attendance analysis.
- Provides reason codes to help HR teams understand flagged records.

### 2. Payroll Anomaly Detection

- Identifies unusual payroll records and payment inconsistencies.
- Combines deterministic rules with Isolation Forest anomaly detection.
- Detects negative net pay and other suspicious payroll patterns.
- Estimates financial exposure associated with flagged records.
- Supports individual and batch payroll analysis.

### 3. Explainable Anomaly Results

- Generates structured reason codes for detected anomalies.
- Provides explanations associated with flagged records.
- Supports consistent interpretation of attendance and payroll anomalies.
- Includes financial exposure information to help prioritize HR review.

Anomaly scores and flags are intended to support human investigation, not automatically determine employee actions.

### 4. Employee Attrition Risk Prediction

- Predicts employee attrition risk using the saved `attrition-v2` model.
- Provides employee-specific risk assessments.
- Returns risk scores and risk categories.
- Exposes attrition predictions through a dedicated API endpoint.

The predictions are intended to support workforce planning and HR review rather than determine employment decisions automatically.

### 5. Conversational HR Assistant

- Classifies employee messages into HR-related intents.
- Uses TF-IDF and Logistic Regression for intent classification.
- Supports FAQ-based responses.
- Integrates with mock HR services for employee-specific queries.
- Supports session-based conversational interactions.
- Uses confidence-based fallback handling.
- Returns structured chatbot responses with intent, confidence, source, and model information.

The chatbot uses the saved `tfidf-lr-intent-1.0` model.

### 6. Resume Ranking

- Evaluates resumes against job descriptions.
- Combines must-have skills, nice-to-have skills, TF-IDF similarity, and experience matching.
- Produces structured candidate ranking scores.
- Returns ranked resume results through the unified API.

The saved model identifier is `resume-rank-v1`.

### 7. Pay Recommendation

- Generates salary recommendations based on the saved pay-band model.
- Returns low, midpoint, and high salary recommendations.
- Supports individual and batch pay recommendations.
- Uses INR as the salary currency in the verified API example.

The saved model identifier is `payband-v1`.

### 8. Workforce Forecasting

- Provides workforce headcount forecasts.
- Supports exit forecasting.
- Includes scenario-based forecasting capabilities.
- Uses the saved `headcount-flow-v1` model.
- Exposes forecast information through dedicated API endpoints.

The forecast notebook, `16_forecast`, was successfully executed during the full workflow verification.

### 9. Unified FastAPI Service

All major CortexHR capabilities are accessible through one versioned API.

Implemented capabilities include:

- Centralized API entry point.
- FastAPI and Pydantic request validation.
- Integrated saved model loading.
- Attendance and payroll anomaly endpoints.
- Attrition risk endpoint.
- HR chatbot endpoint.
- Resume ranking endpoint.
- Pay recommendation endpoints.
- Workforce forecasting endpoints.
- Batch processing for supported operations.
- Health monitoring and model identification.
- Interactive API documentation through Swagger UI.

The API uses `/v1` as its versioned route prefix.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming language | Python 3.12 |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Anomaly detection | Isolation Forest, rule-based detection |
| Gradient boosting | LightGBM |
| Explainable AI | SHAP |
| Statistical modelling | Statsmodels |
| NLP | TF-IDF, Logistic Regression |
| API development | FastAPI, Pydantic, Uvicorn |
| Data validation | Pydantic |
| Model serialization | Joblib |
| Development environment | Jupyter Notebook |
| Testing | Pytest, HTTPX |
| Containerization | Docker |
| Version control | Git, GitHub |

## Project Architecture

```mermaid
flowchart TD
    A["Workforce Data"] --> B["Data Processing and Feature Preparation"]

    B --> C["Attendance Anomaly Detection"]
    B --> D["Payroll Anomaly Detection"]
    B --> E["Attrition Risk Prediction"]
    B --> F["Workforce Forecasting"]

    G["Employee Resumes"] --> H["Resume Ranking"]
    I["Salary and Employee Data"] --> J["Pay Recommendation"]

    K["Employee HR Messages"] --> L["Intent Classification"]
    L --> M["Conversational HR Assistant"]
    N["Mock HR Service"] <--> M

    C --> O["Unified CortexHR API"]
    D --> O
    E --> O
    F --> O
    H --> O
    J --> O
    M --> O

    O --> P["HR Teams and Employees"]
```

The architecture consists of several connected intelligence capabilities exposed through a centralized API.

**Workforce analytics**

- Processes workforce data.
- Detects unusual attendance and payroll patterns.
- Generates employee attrition risk assessments.
- Provides workforce forecasting.

**Recruitment intelligence**

- Evaluates resumes against job descriptions.
- Generates candidate ranking scores.
- Provides structured salary recommendations.

**Conversational HR assistance**

- Classifies employee messages.
- Handles HR-related queries.
- Integrates with mock HR services.
- Returns structured conversational responses.

**Unified API layer**

- Integrates all major capabilities.
- Loads and serves the saved model artifacts.
- Validates incoming requests.
- Provides health checks and API documentation.

All capabilities are accessible through one CortexHR API service.

## Running the Project Locally

### Prerequisites

- Python 3.12.7.
- Git.
- pip.
- Internet connection for initial dependency installation.

### 1. Clone the repository

```bash
git clone https://github.com/jeffyjohnbinu/cortexhr.git
cd cortexhr
```

Navigate to the Phase 4 project directory:

```bash
cd phases/phase-4
```

### 2. Create a virtual environment

**Windows (Command Prompt):**

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate
```

**Windows (PowerShell):**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS/Linux:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Verify the Python version:

```bash
python --version
```

Expected version:

```text
Python 3.12.7
```

### 3. Upgrade pip

```bash
python -m pip install --upgrade pip
```

### 4. Install dependencies

Install the development, testing, API, and model dependencies:

```bash
python -m pip install -r requirements.txt -r requirements-models.txt
```

The `requirements.txt` file contains the core development and API dependencies.

The `requirements-models.txt` file includes additional dependencies required for model-related functionality, including SHAP and Statsmodels.

The separate `requirements-api.txt` file specifies the runtime dependencies for the API deployment environment.

Check for dependency conflicts:

```bash
python -m pip check
```

A successful installation should report:

```text
No broken requirements found.
```

### 5. Verify package imports

Run:

```bash
python -c "import fastapi, uvicorn, pydantic, pandas, numpy, sklearn, lightgbm, shap, statsmodels, httpx; print('All imports successful')"
```

Expected output:

```text
All imports successful
```

### 6. Run the complete Phase 4 workflow

From the `phase-4` project directory:

```bash
python run_all.py
```

This runs the configured Phase 4 workflow, including the forecast notebook and automated tests.

The recorded successful execution produced:

```text
python 3.12.7 | pandas 2.3.3 | numpy 2.2.6 | scikit-learn 1.5.2

notebook 16_forecast                  OK

pytest: 549 passed, 1 skipped, 21 warnings

total run time: 167s
```

The workflow verifies the forecast notebook and executes the complete automated test suite.

### 7. Start the unified CortexHR API

From the `phase-4` project directory, run:

```bash
python serve.py
```

Wait until the terminal displays a message similar to:

```text
INFO:     Started server process
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000
```

Keep this terminal window open while using the API.

The service listens on port `8000` by default.

### 8. Open the API documentation

Open the following address in your web browser:

http://127.0.0.1:8000/docs

The Swagger UI provides interactive API documentation and allows you to:

- Inspect available API endpoints.
- View request and response schemas.
- Submit test requests.
- Examine API responses.
- Verify individual CortexHR capabilities.

The OpenAPI specification is available at:

http://127.0.0.1:8000/openapi.json

### 9. Check API health

Open a second Command Prompt or terminal window. Do not stop the running API server.

Run:

```cmd
curl http://127.0.0.1:8000/v1/health
```

A successful response should contain information similar to:

```json
{
  "status": "ok",
  "service": "cortexhr",
  "api_version": "1.0.0",
  "models": {
    "attendance": "iforest-rules-attendance-1.0",
    "payroll": "iforest-rules-payroll-1.0",
    "chat": "tfidf-lr-intent-1.0",
    "attrition": "attrition-v2",
    "pay_band": "payband-v1",
    "resume_ranker": "resume-rank-v1",
    "forecast": "headcount-flow-v1"
  },
  "max_batch_rows": 1000,
  "auth": "disabled",
  "mock_hr": "up"
}
```

The health endpoint reports:

- API status and version.
- Loaded model identifiers.
- Maximum batch size.
- Authentication status.
- Mock HR service availability.

The exact response may differ depending on the runtime configuration.

### 10. Run API smoke tests

Keep the CortexHR API running.

Open another terminal window and navigate to the Phase 4 directory:

```cmd
cd /d "C:\Users\jeffy\cortexhr\phases\phase-4"
```

Activate the virtual environment:

```cmd
.venv\Scripts\activate
```

Run the included API smoke test:

```cmd
python smoke_test.py
```

The smoke test checks the main API capabilities, including:

- Health and model loading.
- Workforce forecasting.
- Employee attrition risk.
- Payroll anomaly detection.
- Attendance anomaly detection.
- FAQ chatbot interaction.
- Mock HR service chatbot interaction.
- Resume ranking.
- Pay recommendations.
- API key development mode.
- Invalid request validation.

A successful verification should report:

```text
11 of 11 checks passed against http://127.0.0.1:8000
```

This verifies that the local API responds successfully to the included smoke-test requests.

## API Overview

The unified CortexHR service exposes endpoints for workforce analytics, recruitment intelligence, pay recommendations, and conversational HR assistance.

| Endpoint | Method | Purpose |
|---|---|---|
| `/v1/health` | GET | API health check and model status |
| `/v1/anomaly/attendance` | POST | Attendance anomaly analysis |
| `/v1/anomaly/payroll` | POST | Payroll anomaly analysis |
| `/v1/anomaly/attendance/batch` | POST | Batch attendance analysis |
| `/v1/anomaly/payroll/batch` | POST | Batch payroll analysis |
| `/v1/attrition/risk/{employee_id}` | GET | Employee attrition risk lookup |
| `/v1/resumes/rank` | POST | Resume ranking against a job description |
| `/v1/pay/recommend` | POST | Individual pay recommendation |
| `/v1/pay/recommend/batch` | POST | Batch pay recommendations |
| `/v1/forecast` | GET | Workforce headcount forecast |
| `/v1/forecast/exits` | GET | Workforce exit forecast |
| `/v1/forecast/scenario` | POST | Scenario-based workforce forecast |
| `/v1/chat` | POST | Conversational HR interaction |

Interactive request and response schemas are available through `/docs`.

The API uses Pydantic request validation and returns appropriate validation errors for invalid input.

## Configuration and Deployment Requirements

### Environment Variables

The API supports the following configuration variables:

| Variable | Purpose |
|---|---|
| `CORTEXHR_API_KEY` | API authentication secret |
| `PORT` | API listening port; default 8000 |
| `HOST` | API host configuration |
| `MOCK_HR_PORT` | Mock HR service port; default 9000 |

### API Authentication

The API supports configuration through `CORTEXHR_API_KEY`.

The local verification environment reported:

```json
{
  "auth": "disabled"
}
```

This indicates that authentication was disabled during the recorded development verification.

For production deployment, configure `CORTEXHR_API_KEY` as a secret environment variable on the hosting platform.

Never commit API keys, passwords, or other secrets to the Git repository.

### Docker Support

The project includes a `Dockerfile` and `.dockerignore` for container-based deployment.

The service can be started using:

```bash
python serve.py
```

or through the Docker configuration.

### Production Health Check

The recommended health-check endpoint is:

```text
/v1/health
```

The deployment environment should use this endpoint to verify service availability.

### Deployment Status

The local API has been started and verified successfully.

However, public production deployment has not yet been performed.

The Docker configuration and deployment requirements are included in the project, but live hosting, environment configuration, production authentication, and public URL verification remain separate deployment steps.

## Verification and Testing

The Phase 4 project was verified using a fresh GitHub clone and a newly created Python 3.12.7 virtual environment.

The verification included dependency checks, package imports, the full automated test suite, the project workflow, API startup, endpoint discovery, health checks, and API smoke testing.

### 1. Environment Verification

| Check | Result |
|---|---|
| Python version | 3.12.7 |
| Pandas | 2.3.3 |
| NumPy | 2.2.6 |
| Scikit-learn | 1.5.2 |
| Dependency check | No broken requirements |
| Required package imports | Successful |

### 2. Automated Test Results

The complete automated test suite was executed using:

```bash
python -m pytest -v
```

Recorded results:

| Metric | Result |
|---|---:|
| Passed | 549 |
| Skipped | 1 |
| Failed | 0 |
| Warnings | 21 |
| Execution time | 111.75 seconds |

All executed tests passed successfully.

One test was skipped according to the test suite's configuration. The 21 warnings did not prevent successful test execution.

### 3. Full Workflow Verification

The complete project workflow was executed using:

```bash
python run_all.py
```

Recorded results:

| Component | Result |
|---|---|
| Python environment | Verified |
| Forecast notebook (`16_forecast`) | OK |
| Automated tests | 549 passed |
| Skipped tests | 1 |
| Failed tests | 0 |
| Total execution time | 167 seconds |

The forecast notebook completed successfully, followed by the automated test suite.

### 4. API Verification

The API was started using:

```bash
python serve.py
```

The application startup completed successfully, and Uvicorn began listening on port `8000`.

The health endpoint returned:

- Status: `ok`
- Service: `cortexhr`
- API version: `1.0.0`
- Loaded models: 7
- Maximum batch rows: 1000
- Mock HR service: `up`
- Authentication: `disabled`

### 5. API Smoke Test Results

The included smoke test was executed using:

```bash
python smoke_test.py
```

Recorded results:

| Test | Result |
|---|---|
| API health and model loading | PASS |
| Workforce forecast | PASS |
| Attrition risk prediction | PASS |
| Payroll anomaly detection | PASS |
| Attendance anomaly detection | PASS |
| FAQ chatbot interaction | PASS |
| Mock HR service interaction | PASS |
| Resume ranking | PASS |
| Pay recommendation | PASS |
| API key development mode | PASS |
| Invalid input validation | PASS |
| **Total** | **11/11 PASS** |

Additional verified examples included:

- Forecast output: 444.6 for the reported October 2026 forecast.
- Attrition prediction: Low risk, score 0.104.
- Payroll anomaly: `NEGATIVE_NET_PAY`.
- Attendance anomaly: `NO_ATTENDANCE`.
- FAQ chatbot intent: `hr_policy_leave`.
- HR service chatbot intent: `leave_balance`.
- Resume ranking: Candidate A ranked first with a score of 0.76.
- Pay recommendation: ₹207,000 / ₹230,000 / ₹255,000.

These values represent recorded smoke-test examples and are not universal model performance guarantees.

### Overall Verification Summary

| Verification Stage | Result |
|---|---|
| Fresh GitHub clone | Successful |
| Python environment | Successful |
| Dependency installation | Successful |
| Package imports | Successful |
| Automated test suite | 549 passed, 1 skipped |
| Full project workflow | Successful |
| Forecast notebook | Successful |
| API startup | Successful |
| Health endpoint | Successful |
| API smoke tests | 11/11 passed |
| Production deployment | Not performed |

The recorded results confirm that the local Phase 4 project passed its automated and API-level verification.

## Limitations

- **Dataset limitations:** Model behaviour is based on the available project datasets and may differ on larger or real-world HR datasets.
- **Anomaly detection:** Legitimate workforce variations can be flagged. Human review is necessary before taking action.
- **Attrition predictions:** Risk scores are predictive indicators and should not be treated as definitive employee outcomes.
- **Resume ranking:** Candidate ranking depends on the quality of resumes, job descriptions, and the configured matching approach.
- **Pay recommendations:** Salary recommendations are model-generated estimates and require review against actual organizational compensation policies.
- **Forecasting:** Workforce forecasts depend on available historical data and modelling assumptions.
- **Mock integrations:** HR interactions use mock services rather than live enterprise HR systems.
- **Authentication:** Authentication was disabled in the recorded local verification. Production authentication must be configured and tested.
- **Production readiness:** Hosting, persistent storage, monitoring, audit logging, security hardening, and production configuration require additional validation.
- **Model monitoring:** The system requires ongoing monitoring to identify changes in data distributions and model performance.

## Future Improvements

- Deploy the unified API to a suitable cloud hosting platform.
- Enable and verify production API authentication.
- Integrate with real HR management systems.
- Introduce persistent storage for employee and conversational data.
- Improve anomaly detection using larger and more diverse datasets.
- Expand resume ranking and recruitment intelligence capabilities.
- Improve pay recommendation accuracy with additional compensation data.
- Enhance workforce forecasting with new operational indicators.
- Introduce monitoring, audit logging, and model performance tracking.
- Implement production-grade security, access control, and error monitoring.
- Evaluate all models on new and independently collected datasets.

## Project Structure

```text
phase-4/
├── 03_Data/
├── 04_Validation_Vault/
├── 05_Starter/
├── api/
├── artifact_backups/
├── docs/
├── models/
├── notebooks/
├── reports/
├── tests/
├── tools/
├── anomaly.py
├── anomaly_results.py
├── attrition_model.py
├── attrition_risk.py
├── dialogue.py
├── export_models.py
├── fairness_audit.py
├── features.py
├── forecast.py
├── forecast_evidence.py
├── hr_client.py
├── nlu.py
├── payroll_anomaly.py
├── pay_model.py
├── resume_rank.py
├── serve.py
├── slots.py
├── smoke_test.py
├── run_all.py
├── Dockerfile
├── requirements.txt
├── requirements-api.txt
├── requirements-models.txt
└── README.md
```

## Project History

CortexHR was developed across four phases.

### Phase 1: Foundation (Tasks 1–4)

The first phase established the workforce analytics foundation.

Key capabilities included:

- Workforce data auditing.
- Feature engineering and data preparation.
- Attrition modelling and baseline comparisons.
- Model evaluation and calibration.
- Risk-band analysis.
- Initial workforce anomaly detection foundations.

### Phase 2: Core Development (Tasks 5–10)

The second phase extended the project with:

- Attendance anomaly detection.
- Payroll anomaly detection.
- Explainable anomaly results and reason catalogues.
- FastAPI anomaly service development.
- HR intent classification.
- Conversational HR assistant development.
- Session memory and slot filling.
- Role-based access control.
- Mock HR service integration.
- Automated testing and model export.

### Phase 3: Intelligence (Tasks 11–15)

The third phase introduced additional workforce intelligence capabilities.

Key developments included:

- Resume ranking against job descriptions.
- Resume ranking evaluation and fairness auditing.
- Advanced attrition modelling using LightGBM.
- Explainable attrition risk analysis using SHAP.
- Salary prediction and pay-band recommendations.
- Model evaluation and validation evidence.

### Phase 4: Unified API and Release (Task 17)

The fourth phase integrates the existing CortexHR capabilities into one advanced API.

Key developments included:

- Unified FastAPI service.
- Integration of attendance and payroll anomaly detection.
- Attrition risk prediction.
- Conversational HR assistance.
- Resume ranking.
- Pay recommendations.
- Workforce forecasting.
- Centralized model loading.
- Health checks and API documentation.
- API smoke testing.
- Docker and deployment configuration.
- Full automated verification.

Phase 4 represents the transition from separate workforce intelligence capabilities to one integrated CortexHR API service.

## Repository

**GitHub:** https://github.com/jeffyjohnbinu/cortexhr

**Current development branch:** `main`

**Phase 4 directory:** `phases/phase-4`

---

*Developed as part of the CortexHR AI/ML project for Zenith Nova Technologies, part of Aura Workforce. This repository contains a workforce analytics and HR assistance prototype intended for development, evaluation, and demonstration purposes.*

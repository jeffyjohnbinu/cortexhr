# CortexHR | AI-Powered Workforce Analytics & HR Assistant

## Project Overview

CortexHR is an AI-powered workforce analytics and HR assistance platform developed for **Zenith Nova Technologies, part of Aura Workforce**.

The platform combines machine learning, anomaly detection, predictive analytics, natural language processing, recruitment intelligence, conversational AI, and model monitoring to support HR teams in understanding workforce patterns and reviewing potential issues.

Developed across four phases, CortexHR brings together:

- Attendance and payroll anomaly detection.
- Employee attrition risk prediction.
- Workforce headcount and exit forecasting.
- Resume ranking and candidate matching.
- Salary and pay-band recommendations.
- Conversational HR assistance.
- Model drift and fairness monitoring.
- A unified versioned FastAPI backend.
- A Streamlit-based HR console.

Phase 4 integrates the capabilities developed in earlier phases into a unified API and a deployed application with monitoring, release documentation, and operational safeguards.

The system is a demonstration and evaluation prototype. It uses project datasets, saved model artifacts, and mock HR services rather than a fully integrated enterprise HR infrastructure.

## Project Status

| Component | Status |
|---|---|
| Phase 1: Workforce analytics foundation | Completed |
| Phase 2: Core HR intelligence | Completed |
| Phase 3: Advanced workforce intelligence | Completed |
| Task 16: Workforce forecasting | Implemented |
| Task 17: Unified FastAPI service | Implemented |
| Task 18: Model monitoring and drift alerts | Implemented |
| Task 19: HR console and application integration | Implemented |
| Task 20: Release preparation and cold-start handling | Implemented |
| Backend deployment | Deployed on Render |
| Frontend deployment | Deployed on Render |
| Public application verification | Requires continued end-to-end testing |

### Deployed Application

**Frontend: Streamlit HR Console**

https://cortexhr-console-u3i7.onrender.com/

**Backend: FastAPI Service**

https://cortexhr.onrender.com/

**API Health Endpoint**

https://cortexhr.onrender.com/v1/health

**API Documentation**

https://cortexhr.onrender.com/docs

The frontend and backend are deployed as separate services. The frontend communicates with the backend through the versioned API.

Both services use Render's free hosting tier. Free instances may sleep after inactivity, resulting in a delay during the first request.

## Key Features

### 1. Attendance Anomaly Detection

- Identifies unusual attendance patterns.
- Combines deterministic rules and machine-learning detection.
- Flags potentially inconsistent attendance records.
- Supports individual and batch analysis.
- Provides structured reason codes for flagged records.

### 2. Payroll Anomaly Detection

- Identifies unusual payroll records and payment inconsistencies.
- Combines rule-based checks with Isolation Forest.
- Detects suspicious payroll patterns, including negative net pay.
- Provides anomaly flags and structured explanations.
- Supports financial exposure analysis and HR review.

### 3. Explainable Anomaly Results

- Generates structured reason codes.
- Provides explanations associated with detected anomalies.
- Helps HR teams understand why a record was flagged.
- Supports consistent review of attendance and payroll issues.

Anomaly flags are indicators for investigation, not proof of misconduct or automatic grounds for employee action.

### 4. Employee Attrition Risk Prediction

- Uses the saved `attrition-v2` model.
- Produces employee-specific attrition risk assessments.
- Returns risk scores and risk categories.
- Supports workforce planning and HR review.
- Uses explainability outputs to support interpretation.

Attrition scores are predictive estimates and must not be treated as definitive employee outcomes.

### 5. Conversational HR Assistant

- Classifies employee messages into HR-related intents.
- Uses TF-IDF and Logistic Regression for intent classification.
- Supports FAQ-based responses.
- Integrates with mock HR services for employee-specific queries.
- Supports session-based conversations.
- Uses confidence-based fallback handling.
- Returns structured responses with intent, confidence, source, and model information.

The saved intent model is `tfidf-lr-intent-1.0`.

Employee-specific information must be handled according to the application's access controls and privacy rules.

### 6. Resume Ranking

- Evaluates resumes against job descriptions.
- Combines must-have skills, nice-to-have skills, TF-IDF similarity, and experience matching.
- Produces structured candidate scores and rankings.
- Supports recruitment evaluation through the unified API.

The saved model identifier is `resume-rank-v1`.

### 7. Pay Recommendation

- Generates salary recommendations using the saved pay-band model.
- Returns low, midpoint, and high salary recommendations.
- Supports individual and batch recommendations.
- Uses structured compensation inputs rather than relying on job titles alone.

The saved model identifier is `payband-v1`.

### 8. Workforce Forecasting

- Generates workforce headcount forecasts.
- Supports employee exit forecasting.
- Includes scenario-based forecasting.
- Provides forecast uncertainty information.
- Uses the saved `headcount-flow-v1` model.

Forecasts are estimates based on historical workforce data and documented modelling assumptions.

### 9. Model Monitoring and Drift Detection

Task 18 introduces a monitoring process for evaluating incoming workforce data and selected fairness indicators.

Implemented capabilities include:

- Population Stability Index (PSI) monitoring for eight attrition features.
- Feature-level drift classifications.
- Overall monitoring status: `OK`, `WATCH`, or `ALERT`.
- Twin-resume fairness comparisons.
- Pay recommendation fairness checks.
- Structured JSON monitoring reports.
- Report timestamp, age, and freshness information.
- Scheduled and manually triggered GitHub Actions execution.

Run monitoring locally:

```bash
python monitor.py
```

The generated report is stored at:

```text
models/monitoring/latest_status.json
```

The monitoring endpoint is:

```text
GET /v1/monitoring
```

The endpoint returns the latest available report. It does not independently execute the monitoring process.

| Status | Meaning |
|---|---|
| `OK` | No monitored condition currently requires attention |
| `WATCH` | A monitored condition requires review |
| `ALERT` | A monitored condition has crossed an alert threshold |

A drift alert indicates a change in data distribution. It does not automatically establish that model accuracy has declined.

### 10. Unified FastAPI Backend

Task 17 integrates the major CortexHR capabilities into one versioned FastAPI service.

Implemented capabilities include:

- Centralized model loading.
- Versioned `/v1` routes.
- Pydantic request validation.
- Attendance and payroll anomaly detection.
- Attrition risk prediction.
- Conversational HR assistance.
- Resume ranking.
- Pay recommendations.
- Workforce forecasting.
- Batch processing for supported operations.
- Health checks and model identification.
- Monitoring report access.
- Interactive Swagger documentation.

The backend loads saved model artifacts during application startup and verifies model integrity against `models/manifest.json`.

### 11. Streamlit HR Console

Task 19 introduces a web-based HR console connected to the unified FastAPI backend.

The console provides a graphical interface for interacting with CortexHR capabilities without requiring users to submit API requests manually.

It brings together the platform's workforce analytics, anomaly review, recruitment intelligence, pay recommendations, and HR assistance workflows.

The console is designed to support HR users in:

- Reviewing workforce analytics.
- Inspecting flagged attendance and payroll records.
- Understanding anomaly reason codes.
- Reviewing employee risk information.
- Accessing recruitment and compensation capabilities.
- Interacting with the HR assistant.
- Viewing information returned by the backend.

AI-generated results are presented as decision-support information and require appropriate human review.

### 12. Backend Cold-Start Handling

Task 20 addresses delays caused by inactive Render Free instances.

The frontend includes backend availability checks before sending requests to other API endpoints.

The implemented handling includes:

- Calling `/v1/health` to wake and check the backend.
- Retrying health checks at five-second intervals.
- A maximum waiting period of 180 seconds.
- A ten-second request timeout.
- A successful health-check cache of ten minutes.
- A manual retry option that clears the cached health state.
- Preventing monitoring requests when the backend health check fails.
- Displaying a loading or waiting state while the backend starts.

This helps users understand the delay when the backend is waking up instead of immediately encountering an unexplained connection failure.

The first request can still take longer because of the hosting platform's cold-start behaviour.

### 13. Release Preparation and Documentation

Task 20 also includes release-readiness work, including:

- Architecture documentation.
- Model cards and model information.
- Validation and audit documentation.
- Release and handover documentation.
- Supporting evaluation reports.
- Final audit scripts and tests.
- Deployment and demonstration preparation.

The model manifest contains SHA-256 checksums for selected saved artifacts. The backend verifies these checksums before loading the corresponding models.

This integrity check helps prevent the application from silently loading modified or corrupted model files.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming language | Python |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Anomaly detection | Isolation Forest, rule-based detection |
| Gradient boosting | LightGBM |
| Explainable AI | SHAP |
| Statistical modelling | Statsmodels |
| NLP | TF-IDF, Logistic Regression |
| Backend API | FastAPI, Pydantic, Uvicorn |
| Frontend | Streamlit |
| Model serialization | Joblib |
| Testing | Pytest, HTTPX |
| Containerization | Docker |
| Automation | GitHub Actions |
| Monitoring | PSI, fairness checks |
| Version control | Git, GitHub |
| Deployment | Render |

## Project Architecture

```mermaid
flowchart TD
    A["Workforce and HR Data"] --> B["Data Processing"]

    B --> C["Attendance Anomaly Detection"]
    B --> D["Payroll Anomaly Detection"]
    B --> E["Attrition Risk Prediction"]
    B --> F["Workforce Forecasting"]

    G["Employee Resumes"] --> H["Resume Ranking"]
    I["Compensation Data"] --> J["Pay Recommendation"]

    K["Employee HR Messages"] --> L["Intent Classification"]
    L --> M["Conversational HR Assistant"]
    N["Mock HR Services"] <--> M

    C --> O["Unified FastAPI Backend"]
    D --> O
    E --> O
    F --> O
    H --> O
    J --> O
    M --> O

    O <--> P["Streamlit HR Console"]

    Q["Monitoring Process"] --> R["PSI and Fairness Checks"]
    R --> S["Monitoring Report"]
    S --> O

    T["GitHub Actions"] --> Q
```

### Deployment Architecture

```mermaid
flowchart TD
    A["HR User"] --> B["Streamlit Frontend on Render"]
    B --> C["Backend Health Check"]
    C --> D["FastAPI Backend on Render"]
    D --> E["Saved Models and Model Manifest"]
    D --> F["Workforce Intelligence Endpoints"]
    D --> G["HR Assistant and Mock Services"]
    D --> H["Monitoring Endpoint"]
```

The frontend and backend are independent Render services. The frontend communicates with the backend using HTTP requests.

The backend is responsible for model loading, request validation, business logic, and API responses. The frontend provides the user-facing interface.

## API Overview

The unified API uses the `/v1` route prefix.

| Endpoint | Method | Purpose |
|---|---|---|
| `/v1/health` | GET | API health and model status |
| `/v1/anomaly/attendance` | POST | Attendance anomaly analysis |
| `/v1/anomaly/payroll` | POST | Payroll anomaly analysis |
| `/v1/anomaly/attendance/batch` | POST | Batch attendance analysis |
| `/v1/anomaly/payroll/batch` | POST | Batch payroll analysis |
| `/v1/attrition/risk/{employee_id}` | GET | Employee attrition risk |
| `/v1/resumes/rank` | POST | Resume ranking |
| `/v1/pay/recommend` | POST | Individual pay recommendation |
| `/v1/pay/recommend/batch` | POST | Batch pay recommendations |
| `/v1/forecast` | GET | Workforce headcount forecast |
| `/v1/forecast/exits` | GET | Workforce exit forecast |
| `/v1/forecast/scenario` | POST | Scenario-based forecast |
| `/v1/chat` | POST | Conversational HR assistance |
| `/v1/monitoring` | GET | Latest monitoring report |

Interactive API documentation:

```text
/docs
```

OpenAPI specification:

```text
/openapi.json
```

The API documentation is available locally at `http://127.0.0.1:8000/docs` when running the service locally.

## Running the Project Locally

### Prerequisites

- Python 3.12.
- Git.
- pip.
- Internet connection for initial dependency installation.

### 1. Clone the repository

```bash
git clone https://github.com/jeffyjohnbinu/cortexhr.git
cd cortexhr
cd phases/phase-4
```

### 2. Create a virtual environment

**Windows Command Prompt**

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS/Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Verify:

```bash
python --version
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt -r requirements-models.txt
```

Check dependency consistency:

```bash
python -m pip check
```

The API deployment requirements are maintained separately in `requirements-api.txt`.

### 4. Run the project workflow

```bash
python run_all.py
```

This executes the configured project workflow, including the forecast notebook and automated tests.

### 5. Run model monitoring

```bash
python monitor.py
```

The monitoring process generates the latest JSON report under:

```text
models/monitoring/latest_status.json
```

### 6. Start the FastAPI backend

```bash
python serve.py
```

The local API uses port `8000` by default.

Wait for the application startup confirmation before sending requests.

### 7. Open API documentation

```text
http://127.0.0.1:8000/docs
```

### 8. Check API health

```cmd
curl http://127.0.0.1:8000/v1/health
```

### 9. Run API smoke tests

Keep the backend running and open another terminal.

From the Phase 4 directory:

```cmd
.venv\Scripts\activate
python smoke_test.py
```

The smoke test checks the main API capabilities, including health, model loading, forecasting, attrition, anomaly detection, chatbot interaction, resume ranking, pay recommendations, and request validation.

### 10. Start the Streamlit console

The console is maintained separately from the FastAPI backend.

Use the console's own dependency instructions and configured backend URL. Ensure the backend is running before testing the frontend locally.

The deployed console is available at:

https://cortexhr-console-u3i7.onrender.com/

## Configuration and Security

### Environment Variables

The backend supports configuration through environment variables.

| Variable | Purpose |
|---|---|
| `CORTEXHR_API_KEY` | API authentication secret |
| `PORT` | API listening port |
| `HOST` | API host configuration |
| `MOCK_HR_PORT` | Mock HR service port |

The hosting environment may provide the port automatically.

### Security Guidelines

- Never commit passwords, API keys, or other secrets to GitHub.
- Store deployment secrets in the hosting platform's environment settings.
- Keep local environment files out of version control.
- Use appropriate authentication for protected API operations.
- Apply employee-specific access restrictions to sensitive HR information.
- Avoid exposing private employee data in logs or monitoring reports.

The public frontend URL is not a substitute for secure authentication and authorization. Production use requires appropriate identity management, access controls, and security validation.

## Monitoring and Fairness

### PSI Drift Monitoring

Population Stability Index compares the distribution of incoming feature values against a reference distribution.

The Phase 4 monitoring process evaluates eight attrition-related features and reports feature-level results.

PSI identifies distribution changes. It does not directly measure predictive accuracy or establish that a model has degraded.

### Resume Fairness

The resume-ranking fairness checks use paired or twin-resume comparisons to evaluate changes in ranking scores when specified candidate attributes are varied.

### Pay Fairness

The pay monitoring process evaluates configured group-level compensation comparisons, including gender and career-break checks.

These checks cover defined scenarios and do not prove that all possible forms of bias have been eliminated.

### Scheduled Monitoring

The workflow is located at:

```text
.github/workflows/monitor.yml
```

It supports scheduled weekly execution and manual triggering through GitHub Actions.

The monitoring API reads the latest available report. The report must be generated by the monitoring process or scheduled workflow.

## Verification and Testing

The project includes automated tests, workflow checks, API smoke tests, monitoring checks, and deployment verification.

The latest Task 20 test result reported during development was:

```text
904 passed
```

This is the reported local test-suite result, not a claim that every public deployment scenario has been independently verified.

### Verification Areas

| Area | Verification |
|---|---|
| Workforce analytics | Automated tests and workflow |
| Anomaly detection | Unit and API tests |
| Attrition prediction | Model and API tests |
| Resume ranking | Ranking and fairness tests |
| Pay recommendation | Model and API tests |
| Workforce forecasting | Forecast workflow and tests |
| HR assistant | Intent and conversation tests |
| Monitoring | PSI and fairness tests |
| Unified API | Endpoint and validation tests |
| Streamlit console | Application and integration checks |
| Cold-start handling | Health-check retry and failure-handling tests |
| Model integrity | Manifest checksum verification |

### Deployment Verification

The deployed backend and frontend are available at their respective Render URLs.

The backend's health endpoint should be checked before relying on the frontend for a demonstration.

Cold-start behaviour should also be tested after a period of inactivity, because Render Free services can take time to wake.

## Limitations

- **Dataset limitations:** Model behaviour depends on the available project datasets.
- **Anomaly detection:** Legitimate workforce variations may be flagged and require human review.
- **Attrition prediction:** Risk scores are estimates, not definitive employee outcomes.
- **Resume ranking:** Results depend on resume quality, job descriptions, and matching configuration.
- **Pay recommendations:** Salary outputs require review against actual compensation policies.
- **Forecasting:** Forecasts depend on historical data and modelling assumptions.
- **Mock integrations:** HR interactions use mock services rather than live enterprise HR systems.
- **Monitoring:** PSI detects distribution changes but does not directly measure model accuracy.
- **Fairness:** Implemented checks cover selected comparisons and do not establish complete freedom from bias.
- **Cold starts:** Free hosting can introduce delays after inactivity.
- **Production readiness:** Enterprise authentication, persistent storage, audit logging, and security hardening require further validation.
- **Human oversight:** AI-generated results are decision-support outputs and must not replace HR judgement.

## Future Improvements

- Integrate with live enterprise HR systems.
- Introduce persistent employee and conversation storage.
- Expand authentication and role-based access controls.
- Improve audit logging and access traceability.
- Add monitoring history and trend visualizations.
- Expand model evaluation using independently collected datasets.
- Improve forecast evaluation and uncertainty calibration.
- Extend drift monitoring to additional model features.
- Add further fairness evaluations and investigation tools.
- Improve deployment reliability and operational observability.

## Project Structure

The repository is organized by development phase:

```text
cortexhr/
├── phases/
│   ├── phase1_all_files/
│   ├── phase2_all_files/
│   ├── phase3_all_files/
│   └── phase-4/
│       ├── .github/
│       │   └── workflows/
│       │       └── monitor.yml
│       ├── 03_Data/
│       ├── 04_Validation_Vault/
│       ├── 05_Starter/
│       ├── api/
│       │   └── app/
│       ├── console/
│       ├── docs/
│       ├── models/
│       │   └── monitoring/
│       ├── notebooks/
│       ├── reports/
│       ├── tests/
│       ├── tools/
│       ├── monitor.py
│       ├── serve.py
│       ├── smoke_test.py
│       ├── run_all.py
│       ├── Dockerfile
│       ├── requirements.txt
│       ├── requirements-api.txt
│       ├── requirements-models.txt
│       └── README.md
└── README.md
```

The exact contents of individual folders may evolve as tasks and supporting documentation are updated.

## Project History

CortexHR was developed across four phases.

### Phase 1: Foundation (Tasks 1–4)

Established the workforce analytics foundation:

- Workforce data auditing.
- Data preparation and feature engineering.
- Attrition modelling and baseline evaluation.
- Model performance assessment.
- Risk-band analysis.

### Phase 2: Core Development (Tasks 5–10)

Introduced core HR intelligence:

- Attendance anomaly detection.
- Payroll anomaly detection.
- Explainable anomaly results.
- FastAPI service foundations.
- HR intent classification.
- Conversational HR assistant.
- Session memory and slot filling.
- Role-based access controls.
- Mock HR service integration.
- Model export and automated testing.

### Phase 3: Advanced Intelligence (Tasks 11–15)

Expanded the analytical capabilities:

- Resume ranking and evaluation.
- Resume-ranking fairness auditing.
- Advanced attrition modelling using LightGBM.
- Explainable attrition risk analysis using SHAP.
- Salary prediction and pay-band recommendations.
- Model validation and supporting evidence.

### Phase 4: Unified Platform, Monitoring and Release (Tasks 16–20)

**Task 16: Workforce Forecasting**

- Headcount forecasting.
- Workforce exit forecasting.
- Scenario-based forecasting.
- Forecast uncertainty and evaluation.

**Task 17: Unified CortexHR API**

- Versioned FastAPI backend.
- Integration of workforce intelligence capabilities.
- Centralized model loading.
- Health checks and API documentation.
- API validation and smoke testing.
- Docker and deployment configuration.

**Task 18: Model Monitoring and Drift Alerts**

- PSI-based monitoring for eight attrition features.
- Feature-level drift classifications.
- Overall `OK`, `WATCH`, and `ALERT` statuses.
- Resume-ranking fairness checks.
- Pay fairness checks.
- JSON monitoring report.
- Monitoring API endpoint.
- Scheduled and manual GitHub Actions workflow.

**Task 19: HR Console and Application Integration**

- Streamlit-based HR console.
- Frontend integration with the unified backend.
- User-facing workforce analytics and HR workflows.
- Anomaly review and explanation.
- Recruitment and compensation functionality.
- Conversational HR assistance.

**Task 20: Release Preparation and Operational Reliability**

- Architecture and model documentation.
- Release-readiness reports and supporting evidence.
- Final audit and validation scripts.
- Deployment and demonstration preparation.
- Backend cold-start handling.
- Health-check retries and loading feedback.
- Model integrity verification.

Phase 4 represents the transition from separate machine-learning capabilities into an integrated, deployable workforce analytics and HR assistance platform.

## Repository

**GitHub:** https://github.com/jeffyjohnbinu/cortexhr

**Branch:** `main`

**Phase 4 directory:** `phases/phase-4`

**Frontend:** https://cortexhr-console-u3i7.onrender.com/

**Backend:** https://cortexhr.onrender.com/

---

*Developed as part of the CortexHR AI/ML project for Zenith Nova Technologies, part of Aura Workforce. CortexHR is a workforce analytics and HR assistance prototype intended for development, evaluation, and demonstration. AI-generated outputs are intended to support human review.*

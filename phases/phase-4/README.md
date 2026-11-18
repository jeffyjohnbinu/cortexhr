# CortexHR | AI-Powered Workforce Analytics & HR Assistant

## Project Overview

CortexHR is an AI-powered workforce analytics and HR assistance system developed for **Zenith Nova Technologies, part of Aura Workforce**.

The project combines machine learning, anomaly detection, natural language processing, predictive analytics, conversational AI, and model monitoring to help HR teams identify unusual workforce patterns, assess employee attrition risk, rank resumes, recommend salary ranges, forecast workforce changes, and support employee HR queries.

Phase 4 extends the earlier CortexHR foundation by integrating the existing workforce intelligence capabilities into one unified, versioned FastAPI service.

The unified API brings together attendance and payroll anomaly detection, attrition prediction, conversational HR assistance, resume ranking, pay recommendations, workforce forecasting, and monitoring.

The system is designed as a locally runnable prototype using project datasets, saved model artifacts, and mock HR services.

## Project Status

- **Development phase:** Phase 4, Task 18
- **Project objective:** Unified CortexHR API, release preparation, and model monitoring
- **API:** Unified FastAPI service
- **Monitoring:** PSI drift monitoring and fairness checks implemented
- **Automated tests:** 588 passed, 1 skipped, 21 warnings
- **Full workflow:** Forecast notebook and automated test suite completed successfully
- **Monitoring endpoint:** `/v1/monitoring`
- **Scheduled monitoring:** GitHub Actions workflow, weekly and manually triggerable
- **Local API verification:** Completed
- **Production deployment:** Requires final deployment and production configuration verification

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
- Monitoring status endpoint.
- Interactive API documentation through Swagger UI.

The API uses `/v1` as its versioned route prefix.

### 10. Model Monitoring and Drift Detection

Task 18 introduces a monitoring system to track changes in incoming workforce data and periodically evaluate fairness-related checks.

Implemented capabilities include:

- Population Stability Index (PSI) monitoring for eight attrition model features.
- Feature-level drift status classification.
- Overall monitoring status: `OK`, `WATCH`, or `ALERT`.
- Re-execution of resume-ranking fairness checks using twin-resume comparisons.
- Pay recommendation fairness checks.
- Generation of a structured monitoring report.
- Storage of the latest monitoring report as JSON.
- Monitoring report freshness and age tracking.
- Scheduled and manually triggered monitoring through GitHub Actions.

The monitoring script is:

`monitor.py`

Run it from the Phase 4 project directory:

```bash
python monitor.py
```

The script generates the latest report at:

```text
models/monitoring/latest_status.json
```

The report contains the monitoring timestamp, overall status, feature-level drift results, and fairness-check results.

The monitoring status is classified as follows:

| Status | Meaning |
|---|---|
| `OK` | No monitored condition currently requires attention |
| `WATCH` | A monitored condition requires review |
| `ALERT` | A monitored condition has crossed the alert threshold |

An `ALERT` is a monitoring signal, not an automatic model failure or an instruction to take action against an employee. It should trigger investigation of the data, reference population, and model behaviour.

### 11. Monitoring API Endpoint

Task 18 adds:

`GET /v1/monitoring`

The endpoint returns the latest stored monitoring report.

It provides:

- Overall monitoring status.
- Latest monitoring timestamp.
- Report age.
- Report freshness information.
- PSI drift results.
- Fairness-check summary.

The endpoint reads the report generated by `monitor.py`. It does not independently execute the monitoring process.

The endpoint uses API key authentication when `CORTEXHR_API_KEY` is configured.

Expected behaviour:

- A valid API key returns the latest available monitoring report.
- A missing or invalid API key returns an authentication error when authentication is enabled.
- If no valid monitoring report is available, the endpoint returns an appropriate service-unavailable response.

The monitoring endpoint provides aggregate monitoring information and does not expose individual employee or resume text.

### 12. Scheduled Monitoring Workflow

Task 18 also introduces a GitHub Actions workflow:

```text
.github/workflows/monitor.yml
```

The workflow supports:

- Scheduled weekly execution on Monday.
- Manual execution through GitHub Actions.
- Running the monitoring script.
- Generating the latest monitoring report.

The scheduled workflow provides a repeatable way to execute monitoring without manually starting the script each time.

The monitoring report generated during a workflow run is an execution artifact. The local runtime report is not automatically committed to the repository.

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
| Automation | GitHub Actions |
| Monitoring | Population Stability Index (PSI), fairness checks |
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

    P["Monitoring Script"] --> Q["PSI Drift and Fairness Checks"]
    Q --> R["Latest Monitoring Report"]
    R --> S["Monitoring API Endpoint"]

    O --> T["HR Teams and Employees"]
    S --> T
```

The architecture consists of connected intelligence capabilities exposed through a centralized API, with a separate monitoring process that generates reports for the monitoring endpoint.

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

- Integrates the major capabilities.
- Loads and serves saved model artifacts.
- Validates incoming requests.
- Provides health checks and API documentation.
- Exposes the latest monitoring report.

**Monitoring layer**

- Calculates PSI drift for monitored attrition features.
- Runs resume-ranking and pay fairness checks.
- Generates an overall monitoring status.
- Stores the latest report for API access.
- Supports scheduled execution through GitHub Actions.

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

The latest recorded successful Task 18 execution produced:

```text
Forecast notebook: OK

pytest: 588 passed, 1 skipped, 21 warnings
```

The workflow verifies the forecast notebook and executes the complete automated test suite.

### 7. Run model monitoring

From the `phase-4` project directory:

```bash
python monitor.py
```

The monitoring script:

1. Loads the required project data and model artifacts.
2. Calculates PSI for the monitored attrition features.
3. Executes the resume-ranking fairness checks.
4. Executes the pay fairness checks.
5. Determines the overall monitoring status.
6. Writes the report to:

```text
models/monitoring/latest_status.json
```

The script prints the monitoring results and overall status to the terminal.

The report is generated at runtime. It should not be treated as a static result that will remain unchanged between executions.

### 8. Start the unified CortexHR API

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

### 9. Open the API documentation

Open the following address in your web browser:

http://127.0.0.1:8000/docs

The Swagger UI provides interactive API documentation and allows you to:

- Inspect available API endpoints.
- View request and response schemas.
- Submit test requests.
- Examine API responses.
- Verify individual CortexHR capabilities.
- Inspect the monitoring endpoint.

The OpenAPI specification is available at:

http://127.0.0.1:8000/openapi.json

### 10. Check API health

Open a second Command Prompt or terminal window. Do not stop the running API server.

Run:

```cmd
curl http://127.0.0.1:8000/v1/health
```

The health endpoint reports:

- API status and version.
- Loaded model identifiers.
- Maximum batch size.
- Authentication status.
- Mock HR service availability.

The exact response may differ depending on the runtime configuration.

### 11. Check monitoring status

First, ensure that the monitoring script has successfully generated a valid report:

```bash
python monitor.py
```

If API authentication is enabled, configure the API key in the environment used to start the API server:

**Windows Command Prompt:**

```cmd
set CORTEXHR_API_KEY=your-local-test-key
python serve.py
```

Open another terminal and call:

```cmd
curl -H "X-API-Key: your-local-test-key" http://127.0.0.1:8000/v1/monitoring
```

Replace the example key with the same value configured for the API server.

If authentication is disabled, the endpoint can be accessed without the API key.

A successful response includes the latest stored monitoring status, report timestamp, report age, freshness information, and monitoring results.

Possible overall statuses are:

```text
OK
WATCH
ALERT
```

If the report has not been generated or is invalid, the endpoint returns a service-unavailable response rather than inventing a monitoring result.

### 12. Run API smoke tests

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

The previously recorded successful smoke-test result was:

```text
11 of 11 checks passed against http://127.0.0.1:8000
```

This verifies the included API smoke-test requests. Monitoring endpoint verification is covered separately.

## API Overview

The unified CortexHR service exposes endpoints for workforce analytics, recruitment intelligence, pay recommendations, conversational HR assistance, and monitoring.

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
| `/v1/monitoring` | GET | Latest stored drift and fairness monitoring status |

Interactive request and response schemas are available through `/docs`.

The API uses Pydantic request validation and returns appropriate validation errors for invalid input.

## Monitoring Details

### PSI Drift Monitoring

Population Stability Index (PSI) is used to compare the distribution of current feature values against a reference distribution.

Task 18 monitors eight attrition-related features.

The monitoring report includes feature-level PSI values and their corresponding status classifications.

A feature that crosses a configured threshold is marked for review. The overall report status reflects the monitoring results.

PSI indicates distribution changes. It does not independently establish that model accuracy has declined.

### Fairness Monitoring

The monitoring process reruns the project's existing fairness checks.

**Resume-ranking fairness**

- Uses twin-resume comparisons.
- Evaluates whether changing protected information changes ranking scores.
- Checks ranking score differences across paired comparisons.

**Pay recommendation fairness**

- Evaluates group-level recommendation differences.
- Includes gender and career-break fairness checks.
- Reports the resulting fairness measurements and status.

Fairness checks are diagnostic safeguards, not proof that a model is free from every form of bias.

### Monitoring Report

The generated report is stored at:

```text
models/monitoring/latest_status.json
```

It is used by the monitoring API endpoint.

The report is generated by the monitoring process and should be refreshed through `monitor.py` or the scheduled workflow.

### GitHub Actions

The workflow is located at:

```text
.github/workflows/monitor.yml
```

It supports scheduled weekly execution and manual triggering.

To run it manually:

1. Open the CortexHR repository on GitHub.
2. Navigate to the **Actions** tab.
3. Select the monitoring workflow.
4. Choose **Run workflow**.
5. Start the workflow on the intended branch.
6. Review the execution result and logs.

The workflow requires the repository to contain the necessary code, data, and model artifacts. Any additional secrets or configuration required by the workflow must be configured in GitHub Actions settings.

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

The monitoring status endpoint is:

```text
/v1/monitoring
```

The health endpoint checks service availability and model status. The monitoring endpoint returns the latest stored monitoring report.

### Deployment Status

The local API and Task 18 monitoring functionality have been implemented and verified.

Production hosting, environment configuration, persistent monitoring storage, production authentication, and public URL verification must be validated separately before treating the service as production-ready.

## Verification and Testing

The Phase 4 project has been verified through its automated test suite, project workflow, API startup, endpoint checks, and monitoring-specific tests.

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

The complete Phase 4 automated test suite was executed as part of Task 18.

Latest recorded results:

| Metric | Result |
|---|---:|
| Passed | 588 |
| Skipped | 1 |
| Failed | 0 |
| Warnings | 21 |

All executed tests passed successfully.

One test was skipped according to the test suite's configuration. The warnings did not prevent successful test execution.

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
| Automated tests | 588 passed |
| Skipped tests | 1 |
| Failed tests | 0 |
| Warnings | 21 |
| Full workflow | Successful |

### 4. Monitoring Verification

Task 18 monitoring was verified using:

```bash
python monitor.py
```

The monitoring process successfully:

- Calculated PSI drift for eight attrition features.
- Generated feature-level monitoring results.
- Executed resume-ranking fairness checks.
- Executed pay fairness checks.
- Generated an overall monitoring status.
- Stored the latest report in JSON format.

The monitoring report is data-dependent. Its status can change when the monitored data or reference distribution changes.

### 5. Monitoring API Verification

The `/v1/monitoring` endpoint was tested locally.

Verified behaviour included:

| Check | Result |
|---|---|
| Endpoint availability | Verified |
| Request without API key when authentication enabled | HTTP 401 |
| Request with valid API key | HTTP 200 |
| Monitoring report returned | Successful |
| Overall status returned | Successful |
| Report age and freshness returned | Successful |

The monitoring endpoint returned the latest stored report, including its `ALERT` status during the recorded verification.

An `ALERT` represents a detected monitoring condition requiring investigation. It does not mean that the automated tests failed.

### 6. API Smoke Test Results

The included smoke test previously recorded the following results:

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

These smoke-test results are separate from the full automated test count.

### Overall Verification Summary

| Verification Stage | Result |
|---|---|
| Python environment | Verified |
| Dependency installation | Successful |
| Package imports | Successful |
| Automated test suite | 588 passed, 1 skipped |
| Full project workflow | Successful |
| Forecast notebook | Successful |
| API startup | Verified |
| Health endpoint | Verified |
| API smoke tests | 11/11 passed |
| Monitoring script | Verified |
| PSI drift calculations | Verified |
| Resume fairness checks | Verified |
| Pay fairness checks | Verified |
| Monitoring API authentication | Verified |
| Monitoring API response | Verified |

The recorded results confirm that the Phase 4 project passed its automated verification and that the Task 18 monitoring functionality was implemented and tested locally.

## Limitations

- **Dataset limitations:** Model behaviour is based on the available project datasets and may differ on larger or real-world HR datasets.
- **Anomaly detection:** Legitimate workforce variations can be flagged. Human review is necessary before taking action.
- **Attrition predictions:** Risk scores are predictive indicators and should not be treated as definitive employee outcomes.
- **Resume ranking:** Candidate ranking depends on the quality of resumes, job descriptions, and the configured matching approach.
- **Pay recommendations:** Salary recommendations are model-generated estimates and require review against actual organizational compensation policies.
- **Forecasting:** Workforce forecasts depend on available historical data and modelling assumptions.
- **Mock integrations:** HR interactions use mock services rather than live enterprise HR systems.
- **Monitoring reference data:** PSI results depend on the selected reference population. A reference population that differs substantially from the current scoring population can produce misleading drift signals.
- **Monitoring interpretation:** PSI detects distribution changes; it does not directly measure predictive accuracy or prove model degradation.
- **Fairness limitations:** The implemented fairness checks cover specified comparisons and groups. They do not establish that every possible form of bias has been eliminated.
- **Authentication:** Production authentication must be configured and tested before public use.
- **Production readiness:** Hosting, persistent storage, audit logging, security hardening, and production configuration require additional validation.
- **Monitoring availability:** The monitoring endpoint depends on a valid report being generated and available to the API process.
- **Human oversight:** AI-generated outputs are intended to support human review, not replace HR decision-making.

## Future Improvements

- Deploy the unified API to a suitable cloud hosting platform.
- Enable and verify production API authentication.
- Integrate with real HR management systems.
- Introduce persistent storage for employee and conversational data.
- Improve anomaly detection using larger and more diverse datasets.
- Expand resume ranking and recruitment intelligence capabilities.
- Improve pay recommendation accuracy with additional compensation data.
- Enhance workforce forecasting with new operational indicators.
- Extend monitoring to include model performance and prediction-quality measurements.
- Improve reference-population selection and drift investigation.
- Add persistent monitoring history and trend visualization.
- Introduce production-grade audit logging, access control, and error monitoring.
- Evaluate all models on new and independently collected datasets.

## Project Structure

```text
phase-4/
├── .github/
│   └── workflows/
│       └── monitor.yml
├── 03_Data/
├── 04_Validation_Vault/
├── 05_Starter/
├── api/
│   └── app/
│       ├── monitoring.py
│       ├── main.py
│       └── schemas_v1.py
├── artifact_backups/
├── docs/
│   ├── phase2/
│   └── task18_monitoring_report.md
├── models/
│   ├── monitoring/
│   └── ...
├── notebooks/
├── reports/
├── tests/
│   └── test_monitor.py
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
├── monitor.py
├── nlu.py
├── payroll_anomaly.py
├── pay_model.py
├── resume_rank.py
├── serve.py
├── smoke_test.py
├── run_all.py
├── Dockerfile
├── requirements.txt
├── requirements-api.txt
├── requirements-models.txt
└── README.md
```

The `models/monitoring/latest_status.json` file is generated by running the monitoring process. It is a runtime report and may not be present in a fresh clone until monitoring has been executed.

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

### Phase 4: Unified API and Release (Tasks 16–18)

The fourth phase integrates the existing CortexHR capabilities into one advanced API and introduces monitoring.

**Task 16: Workforce Forecasting**

- Headcount forecasting.
- Workforce exit forecasting.
- Scenario-based forecasting.
- Forecast uncertainty and evaluation.

**Task 17: Unified CortexHR API**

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
- Automated verification.

**Task 18: Model Monitoring and Drift Alerts**

- PSI-based drift monitoring for eight attrition features.
- Feature-level drift status classification.
- Overall `OK`, `WATCH`, and `ALERT` monitoring status.
- Resume-ranking twin fairness checks.
- Pay fairness checks.
- JSON monitoring report generation.
- Monitoring report freshness and age tracking.
- `GET /v1/monitoring` API endpoint.
- API key authentication for monitoring access.
- Scheduled weekly GitHub Actions workflow.
- Manual monitoring workflow execution.

Phase 4 represents the transition from separate workforce intelligence capabilities to an integrated API with an operational monitoring process.

## Repository

**GitHub:** https://github.com/jeffyjohnbinu/cortexhr

**Current development branch:** `main`

**Phase 4 directory:** `phases/phase-4`

---

*Developed as part of the CortexHR AI/ML project for Zenith Nova Technologies, part of Aura Workforce. This repository contains a workforce analytics and HR assistance prototype intended for development, evaluation, and demonstration purposes. AI-generated outputs are intended for human review.*

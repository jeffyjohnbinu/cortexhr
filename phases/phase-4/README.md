# CortexHR | AI/ML Workforce Analytics & HR Assistant

CortexHR is an AI-powered workforce analytics and HR decision-support platform developed for **Zenith Nova Technologies, part of Aura Workforce**.

The platform combines workforce analytics, machine learning, explainable AI, anomaly detection, recruitment intelligence, workforce forecasting, REST APIs, monitoring, and conversational HR assistance. It helps HR teams and workforce administrators understand workforce patterns, investigate unusual records, assess employee-related risks, and access HR information through a unified interface.

## Live Application

| Component | Link |
| ----------------------------------------- | ---------------------------------------------------------------- |
| **CortexHR HR Console** | [Open HR Console](https://cortexhr-console-u3i7.onrender.com/) |
| **FastAPI Backend** | [Backend Service](https://cortexhr.onrender.com) |
| **API Health Check / Backend Activation** | [Activate Backend](https://cortexhr.onrender.com/v1/health) |
| **Interactive API Documentation** | [Swagger UI](https://cortexhr.onrender.com/docs) |
| **GitHub Repository** | [CortexHR Repository](https://github.com/jeffyjohnbinu/cortexhr) |

The application uses a Streamlit frontend connected to a FastAPI backend. The backend is deployed separately from the frontend.

## Mentor Verification and Backend Activation

**Important: Mentors must manually activate the backend before opening the CortexHR HR Console.**

CortexHR's FastAPI backend is hosted on Render's free service, which automatically puts the backend to sleep after periods of inactivity. The backend must be awakened before the HR Console can communicate with it.

### Required Access Procedure

**Step 1: Manually activate the backend**

Open the backend health-check link:

[https://cortexhr.onrender.com/v1/health](https://cortexhr.onrender.com/v1/health)

Wait until the backend finishes starting and displays a successful JSON health response. Initial activation may take approximately 50–60 seconds or longer.

**Step 2: Open the CortexHR HR Console**

After the health check succeeds, open:

[https://cortexhr-console-u3i7.onrender.com/](https://cortexhr-console-u3i7.onrender.com/)

**Step 3: Access the application**

Enter the mentor verification access code : @jeffy123

**Step 4: Review CortexHR**

Explore the available workforce analytics, attrition insights, anomaly detection, recruitment intelligence, forecasting, monitoring, and conversational HR assistance features.

### Important Deployment Note

Because the backend uses Render's free hosting service, it may enter a sleep state when inactive. Manually opening the backend health-check link before accessing the Console ensures that the backend has an opportunity to start first.

**Please do not skip Step 1, even if the Console website itself loads successfully.**

### Automatic Backend Wake-Up

The HR Console also includes automatic backend availability checks and wake-up handling. If the backend is sleeping, the Console can attempt to wake it while displaying a waiting or loading message.

However, **mentors must still follow the manual activation procedure above before opening the Console**. The automatic wake-up functionality is an additional safeguard and does not replace the required manual activation step.

### If the Application Does Not Load

If the Console displays a backend wake-up timeout message:

1. Open the [Backend Health Check](https://cortexhr.onrender.com/v1/health) link manually.
2. Wait until a successful JSON health response appears.
3. Return to the [CortexHR HR Console](https://cortexhr-console-u3i7.onrender.com/).
4. Refresh the page or select **Try again** if prompted.

### Team Verification Access

The mentor verification access code will be provided separately through the designated communication channel.

For security, access credentials should not be stored in the public GitHub repository.

## Project Development

CortexHR was developed across four phases, progressing from foundational workforce analytics to an integrated HR intelligence platform.

### Phase 1: Workforce Analytics (Tasks 1–4)

Established the foundation for workforce data analysis and employee attrition modelling.

- Workforce data auditing and quality assessment
- Data cleaning and preprocessing
- Exploratory data analysis and feature engineering
- Baseline machine-learning model development
- Employee attrition prediction
- Employee risk-band analysis

### Phase 2: Core Development (Tasks 5–10)

Extended the project with operational HR analytics and conversational assistance.

- Attendance and payroll anomaly detection
- Explainable anomaly results
- FastAPI service development
- HR intent classification
- Conversational HR assistant
- Session memory, slot filling, and role-based permissions

### Phase 3: Intelligence (Tasks 11–15)

Introduced advanced AI/ML capabilities for recruitment, employee risk analysis, and compensation.

- Resume ranking against job descriptions
- Resume-screening fairness evaluation
- LightGBM-based attrition prediction
- Explainable attrition-risk scoring using SHAP
- Fair salary-band recommendations
- Model evaluation, validation reports, and supporting evidence

### Phase 4: Integration, Monitoring & Deployment (Tasks 16–20)

Brought the individual capabilities together into a unified, deployable HR intelligence application.

- **Workforce Forecasting:** Headcount and employee-exit forecasting, scenario analysis, and uncertainty intervals.
- **Unified API:** Integrated the project's AI/ML capabilities through versioned FastAPI endpoints.
- **Model Monitoring:** PSI-based data-drift checks, resume fairness monitoring, and pay fairness monitoring.
- **HR Console:** Streamlit interface connecting HR users to workforce analytics, anomaly detection, recruitment intelligence, and HR assistance.
- **Release & Deployment:** Documentation, model information, validation evidence, deployment configuration, and application handover preparation.

## System Architecture

The architecture separates the user-facing HR console from the backend API and its underlying analytics and machine-learning components.

```mermaid
flowchart TB
    U["HR Users / Workforce Administrators"]

    subgraph FRONTEND["Frontend Layer"]
        UI["Streamlit HR Console"]
        LOADING["Backend Health Check<br/>Loading & Retry Handling"]
    end

    subgraph BACKEND["Backend Layer"]
        API["FastAPI Application<br/>Versioned /v1 API"]
        AUTH["Request Validation<br/>Access & Permission Checks"]
    end

    subgraph SERVICES["AI/ML & HR Services"]
        WORKFORCE["Workforce Analytics<br/>& Forecasting"]
        ANOMALY["Attendance & Payroll<br/>Anomaly Detection"]
        ATTRITION["Attrition Prediction<br/>& SHAP Explanations"]
        RECRUIT["Resume Ranking<br/>& Fairness Evaluation"]
        PAY["Salary Recommendations<br/>& Pay Fairness"]
        CHAT["Conversational HR<br/>Assistant"]
        MONITOR["Model Monitoring<br/>& Drift Detection"]
    end

    subgraph STORAGE["Models & Evidence"]
        MODELS["Versioned Model Files<br/>& Model Manifest"]
        DATA["Workforce Data<br/>& Supporting Evidence"]
        REPORTS["Monitoring Reports<br/>& Validation Evidence"]
    end

    U --> UI
    UI <--> LOADING
    LOADING --> API
    UI <-->|"HTTP / JSON"| API
    API --> AUTH
    AUTH --> WORKFORCE
    AUTH --> ANOMALY
    AUTH --> ATTRITION
    AUTH --> RECRUIT
    AUTH --> PAY
    AUTH --> CHAT
    AUTH --> MONITOR

    WORKFORCE --> DATA
    ANOMALY --> MODELS
    ATTRITION --> MODELS
    RECRUIT --> MODELS
    PAY --> MODELS
    CHAT --> DATA
    MONITOR --> MODELS
    MONITOR --> REPORTS
```

### Architecture Overview

1. **Frontend:** HR users interact with the Streamlit console.
2. **Connectivity:** The frontend checks backend availability and provides loading feedback when the backend is starting.
3. **API Layer:** FastAPI receives requests, validates inputs, and routes them to the relevant service.
4. **AI/ML Services:** Dedicated modules handle workforce forecasting, anomaly detection, attrition, recruitment, compensation, and HR assistance.
5. **Models and Evidence:** Model files, manifests, workforce data, validation evidence, and monitoring reports support the services.
6. **Monitoring:** Monitoring endpoints expose model and fairness checks for review.

## Technology Stack

| Area | Technologies |
| ------------------- | ----------------------- |
| Programming | Python, SQL |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, LightGBM |
| Explainable AI | SHAP |
| Deep Learning / NLP | TensorFlow, TF-IDF, NLP |
| Backend | FastAPI, Pydantic |
| Frontend | Streamlit |
| Data Visualization | Matplotlib |
| Testing | Pytest |
| Deployment | Render, Docker |
| Version Control | Git, GitHub |

## Repository Structure

```text
cortexhr/
│
├── phases/
│   ├── phase1_all_files/
│   ├── phase2_all_files/
│   ├── phase3_all_files/
│   └── phase-4/
│       ├── api/
│       ├── console/
│       ├── models/
│       ├── tests/
│       ├── docs/
│       └── ...
│
├── .github/
│   └── workflows/
│       └── monitor.yml
│
└── README.md
```

The structure above gives a high-level view of the repository. Refer to the individual phase directories for their complete implementation, documentation, tests, and supporting evidence.

## Validation & Testing

Each phase includes its own implementation and validation work.

Phase 4 includes automated tests covering API integration, service functionality, monitoring, and related application workflows.

**Latest reported Phase 4 test result during development: 904 tests passed.** This is the reported local test-suite result and should be rechecked against the current repository before treating it as a fresh release verification.

## Mentor Setup and Verification

The following steps allow mentors to clone the repository, set up the local environment, and verify the Phase 4 implementation.

### 1. Clone the repository

```cmd
git clone https://github.com/jeffyjohnbinu/cortexhr.git
cd cortexhr
cd phases\phase-4
```

Mentors must have access to the private GitHub repository.

### 2. Check Python

```cmd
py -3.12 --version
```

### 3. Create and activate a virtual environment

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
```

### 4. Install dependencies

From the `phases/phase-4` directory, install the required dependencies:

```cmd
python -m pip install -r requirements.txt
python -m pip install -r requirements-api.txt
python -m pip install -r requirements-models.txt
```

These commands install the Phase 4 project, API, and model dependencies before running the tests and final audit.

Install the dependencies specified in the Phase 4 requirements files. Follow the project instructions for the API, models, and console environments.

### 5. Run automated tests

```cmd
python -m pytest -v
```

### 6. Run the final evaluation audit

```cmd
python final_audit.py
```

Review the generated evaluation report and audit results. A missing historical comparison dataset may cause a comparison to remain unverified.

### 7. Run the project workflow

```cmd
python run_all.py
```

Run this only if the required local datasets, model artifacts, and dependencies are available.

## Running the Application

For local setup, use the instructions and dependency files included in the Phase 4 directory.

The main application components are:

- **Backend:** FastAPI application
- **Frontend:** Streamlit HR console
- **API documentation:** FastAPI Swagger UI at `/docs`

The deployed application links above can be used to access the current public deployment.

## Security & Responsible AI

CortexHR is designed as an HR decision-support platform. Its predictions and recommendations should support, not replace, human decision-making.

Key considerations include:

- Role-based access and permission checks
- Employee-specific privacy protections
- Validation of API inputs
- Explainability for relevant AI/ML outputs
- Resume-screening and compensation fairness checks
- Monitoring for data drift and model performance concerns
- Protection of credentials and environment variables

Sensitive employee information and application secrets should not be committed to the public repository.

## Project Status

CortexHR has progressed from individual workforce analytics notebooks and machine-learning workflows into an integrated HR application with a Streamlit frontend, FastAPI backend, AI/ML services, monitoring capabilities, and public deployment.

The four development phases are maintained in the repository to preserve the project's implementation history and demonstrate its progression.

---

**Repository:** [https://github.com/jeffyjohnbinu/cortexhr](https://github.com/jeffyjohnbinu/cortexhr)

**Application:** [https://cortexhr-console-u3i7.onrender.com/](https://cortexhr-console-u3i7.onrender.com/)

**Backend API:** [https://cortexhr.onrender.com](https://cortexhr.onrender.com)

**Backend Health Check:** [https://cortexhr.onrender.com/v1/health](https://cortexhr.onrender.com/v1/health)

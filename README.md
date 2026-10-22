# CortexHR | AI/ML Workforce Analytics

CortexHR is an AI/ML workforce analytics project developed for **Zenith Nova Technologies, part of Aura Workforce**. It helps explore workforce data quality, prepare reusable machine-learning features, predict employee attrition, evaluate model performance, analyze employee risk bands, and detect unusual attendance patterns. The project is organized by phase, with Phase 1 covering Tasks 1–5 and a structure ready for future phases.

## Live demo

No live demo URL is currently specified. The project can be run locally using the instructions below.

## Features

- **Workforce data auditing:** Identifies data-quality issues, duplicate records, invalid values, and potential target leakage.
- **Feature engineering:** Builds a reusable preprocessing pipeline for workforce analytics.
- **Attrition prediction:** Trains and compares baseline machine-learning models for employee attrition.
- **Model evaluation:** Evaluates performance using classification metrics and ROC-AUC.
- **Risk-band analysis:** Groups predictions into risk bands and analyzes lift and model calibration.
- **Attendance anomaly detection:** Detects unusual attendance records and evaluates anomaly-detection performance.
- **Automated testing:** Includes tests and validation workflows to support reproducibility.
- **Phase-based organization:** Keeps notebooks, source code, tests, documentation, and reports organized under `phases/`.

## Tech stack

- **Language:** Python
- **Data processing:** Pandas, NumPy
- **Machine learning:** Scikit-learn
- **Development:** Jupyter Notebook
- **Testing:** Pytest
- **Version control:** Git and GitHub

## Run it locally

1. Clone the repository:

   ```bash
   git clone https://github.com/jeffyjohnbinu/cortexhr.git
   ```

2. Navigate to the Phase 1 project directory:

   ```bash
   cd cortexhr/phases/phase1_all_files
   ```

3. Create a virtual environment:

   ```bash
   python -m venv .venv
   ```

4. Activate the environment on Windows:

   ```bat
   .venv\Scripts\activate
   ```

   On macOS or Linux:

   ```bash
   source .venv/bin/activate
   ```

5. Install the required dependencies:

   ```bash
   python -m pip install -r requirements.txt
   ```

6. Run the automated tests:

   ```bash
   python -m pytest -v tests/
   ```

7. Run the project validation workflow:

   ```bash
   python run_all.py
   ```

8. Review the generated validation summary, if produced successfully:

   ```text
   reports/phase1_checks.txt
   ```

For more details, see the [Phase 1 README](https://github.com/jeffyjohnbinu/cortexhr/blob/main/phases/phase1_all_files/README.md).

## Architecture

```mermaid
flowchart TD
    A[Workforce Data] --> B[Data Audit]
    B --> C[Feature Engineering]
    C --> D[Attrition Baseline Models]
    D --> E[Model Evaluation]
    E --> F[Calibration and Risk Bands]
    A --> G[Attendance Data Preparation]
    G --> H[Anomaly Detection]
    H --> I[Anomaly Evaluation]
    E --> J[Reports and Visualizations]
    F --> J
    I --> J
    J --> K[Tests and Validation Evidence]
```

The workflow covers workforce data auditing, preprocessing, attrition modelling, model evaluation, and attendance anomaly detection. Reports, tests, and validation outputs provide supporting evidence for the Phase 1 deliverables.

## How I verified it works

Phase 1 includes automated tests, project validation outputs, evaluation tables, and task-specific reports.

- **Data audit:** Reviewed dataset quality, duplicate records, invalid values, and potential leakage.
- **Feature pipeline:** Implemented reusable preprocessing and feature-engineering components.
- **Attrition modelling:** Compared baseline models using evaluation metrics.
- **Model evaluation:** Generated model performance, calibration, lift, and risk-band outputs.
- **Attendance anomaly detection:** Evaluated detected anomalies against available evaluation labels.
- **Automated validation:** Included Pytest tests and the `run_all.py` workflow.

Evidence files include `reports/pytest_output.txt`, `reports/phase1_checks.txt`, `reports/three_row_test_output.txt`, and task-specific evaluation reports where available.

## Limitations and what I would do next

- **Improve model generalization:** Validate models on additional workforce datasets and monitor performance over time.
- **Refine anomaly detection:** Investigate false positives and missed anomalies, then tune detection thresholds.
- **Improve explainability:** Provide clearer reasons behind attrition risk scores and attendance anomaly flags.
- **Extend workforce analytics:** Add payroll anomaly detection and integrate the results into a unified review workflow.
- **Strengthen deployment readiness:** Develop a service interface and monitoring workflow for future phases.

---

**Project:** CortexHR  
**Track:** AI/ML  
**Completed phase:** Phase 1, Tasks 1–5  
**Git tag:** `phase-1`

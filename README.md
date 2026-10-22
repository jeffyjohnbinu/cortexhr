# CortexHR | AI/ML Workforce Analytics

CortexHR is a phase-wise AI/ML project focused on workforce analytics. It includes data quality auditing, feature engineering, employee attrition prediction, model evaluation, risk-band analysis, and attendance anomaly detection.

This repository is organized to hold **Phase 1 and future project phases** in one place.

## Project Structure

```text
cortexhr/
├── .gitignore
├── README.md
└── phases/
    └── phase1_all_files/
        ├── 03_Data/
        │   └── csv/
        ├── docs/
        ├── notebooks/
        ├── reports/
        │   └── figures/
        ├── tests/
        ├── anomaly.py
        ├── evaluation.py
        ├── features.py
        ├── requirements.txt
        ├── run_all.py
        └── README.md
```

## Phase 1: Tasks 1–5

Phase 1 contains the following work:

| Task   | Focus                                                   |
| ------ | ------------------------------------------------------- |
| Task 1 | Workforce data audit and data quality analysis          |
| Task 2 | Feature engineering and reusable preprocessing pipeline |
| Task 3 | Employee attrition baseline models                      |
| Task 4 | Model evaluation, calibration, lift, and risk bands     |
| Task 5 | Attendance anomaly detection and evaluation             |

### Phase 1 Deliverables

- Jupyter notebooks for the task workflows
- Python implementation modules
- Automated tests
- Task summaries and documentation
- Evaluation tables, metrics, and visualizations
- Reproducibility and validation outputs

**Detailed documentation:** [Phase 1 README](phases/phase1_all_files/README.md)

## Technologies

- Python
- Pandas and NumPy
- Scikit-learn
- Jupyter Notebook
- Pytest
- Git and GitHub

## Getting Started

Open a terminal and navigate to the Phase 1 project directory:

```cmd
cd phases/phase1_all_files
```

Create and activate a virtual environment on Windows:

```cmd
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Run the automated tests:

```cmd
python -m pytest -v tests/
```

Run the project validation workflow:

```cmd
python run_all.py
```

Review the generated validation summary in `reports/phase1_checks.txt`.

## Repository Organization

All phases are maintained in this repository. Future phases can be added under `phases/` while preserving the existing Phase 1 implementation and documentation.

---

**Project:** CortexHR
**Track:** AI/ML
**Current completed phase:** Phase 1, Tasks 1–5
**Phase 1 Git tag:** `phase-1`

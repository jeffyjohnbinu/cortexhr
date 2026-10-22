# CortexHR: Phase 1 AI/ML Track

**Project:** CortexHR  
**Phase:** Phase 1, Tasks 1–5  
**Track:** AI/ML  
**Repository:** [CortexHR on GitHub](https://github.com/jeffyjohnbinu/cortexhr)  
**Git Tag:** `phase-1`

## 1. Project Overview

CortexHR is an AI/ML workforce analytics project for Zenith Nova Technologies, part of Aura Workforce. Phase 1 focuses on exploring workforce data, developing reusable machine learning features, building employee attrition baseline models, evaluating model performance, and detecting unusual attendance patterns.

The project is organized into five tasks. Each task includes its implementation, notebook walkthrough, supporting documentation, and evaluation evidence where applicable.

## 2. Repository Structure

```text
Growman-phases/
├── .gitignore
└── phases/
    └── phase1_all_files/
        ├── .gitignore
        ├── README.md
        ├── requirements.txt
        ├── run_all.py
        ├── features.py
        ├── evaluation.py
        ├── anomaly.py
        ├── 03_Data/
        │   └── csv/
        │       ├── attrition_dataset.csv
        │       ├── attendance_monthly_features.csv
        │       ├── payroll_monthly_features.csv
        │       ├── attendance_anomaly_labels.csv
        │       ├── anomaly_baselines.csv
        │       └── baseline_benchmarks.csv
        ├── notebooks/
        │   ├── 01_data_audit.ipynb
        │   ├── 02_feature_pipeline.ipynb
        │   ├── 02_baselines.ipynb
        │   ├── 03_metrics_and_risk_bands.ipynb
        │   ├── 04_attendance_anomaly.ipynb
        │   └── 05_mini_challenge_baseline.ipynb
        ├── docs/
        │   ├── task1_summary.md
        │   ├── task2_summary.md
        │   ├── task3_summary.md
        │   ├── task4_summary.md
        │   ├── task5_summary.md
        │   ├── manager_note.md
        │   └── self_check.md
        ├── reports/
        │   ├── audit_table.csv
        │   ├── audit_table.md
        │   ├── phase1_checks.txt
        │   ├── pytest_output.txt
        │   ├── three_row_test_output.txt
        │   ├── task2_column_decisions.csv
        │   ├── task2_feature_names.csv
        │   ├── task3_baseline_scores.csv
        │   ├── task3_benchmark_comparison.csv
        │   ├── task3_oof_probabilities.csv
        │   ├── task3_tree_overfit.csv
        │   ├── task4_by_source.csv
        │   ├── task4_lift_table.csv
        │   ├── task4_risk_band_table.csv
        │   ├── task4_scored_with_bands.csv
        │   ├── task5_flags_frozen.csv
        │   ├── task5_metrics.csv
        │   ├── task5_posthoc_v2.csv
        │   ├── task5_precision_at_k.csv
        │   ├── task5_recall_by_type.csv
        │   └── figures/
        │       ├── class_balance.png
        │       ├── leakage_auc.png
        │       ├── task3_baselines_vs_benchmark.png
        │       ├── task3_tree_overfit.png
        │       ├── task4_calibration.png
        │       ├── task4_lift_chart.png
        │       ├── task4_risk_bands.png
        │       ├── task5_precision_at_k.png
        │       └── task5_recall_by_type.png
        └── tests/
            ├── test_features.py
            ├── test_evaluation.py
            └── test_anomaly.py
```

## 3. Task-by-Task Breakdown

### Task 1: Data Audit and Exploration

**Objective:** Inspect the workforce attrition dataset, identify data quality issues, examine the target distribution, and investigate potential data leakage.

**Key files**
- `notebooks/01_data_audit.ipynb`: Data exploration and audit workflow.
- `03_Data/csv/attrition_dataset.csv`: Attrition dataset.
- `reports/audit_table.md` and `reports/audit_table.csv`: Audit findings and proposed handling.
- `reports/figures/class_balance.png`: Target class distribution.
- `reports/figures/leakage_auc.png`: Leakage investigation evidence.
- `docs/task1_summary.md`: Task summary and answers.

### Task 2: Feature Engineering and Data Pipeline

**Objective:** Build a reusable feature preparation pipeline for workforce data.

**Key files**
- `features.py`: Reusable `build_pipeline()` implementation.
- `notebooks/02_feature_pipeline.ipynb`: Pipeline walkthrough.
- `tests/test_features.py`: Feature pipeline tests.
- `reports/task2_column_decisions.csv`: Column handling decisions.
- `reports/task2_feature_names.csv`: Generated feature names.
- `docs/task2_summary.md`: Task summary.

### Task 3: Attrition Baseline Models

**Objective:** Train and compare baseline models for employee attrition prediction.

**Key files**
- `notebooks/02_baselines.ipynb`: Model training and comparison.
- `features.py`: Shared feature preparation pipeline.
- `03_Data/csv/baseline_benchmarks.csv`: Benchmark reference data.
- `reports/task3_baseline_scores.csv`: Baseline model scores.
- `reports/task3_benchmark_comparison.csv`: Benchmark comparison.
- `reports/task3_oof_probabilities.csv`: Out-of-fold predictions.
- `reports/task3_tree_overfit.csv`: Decision-tree overfitting analysis.
- `reports/figures/task3_baselines_vs_benchmark.png`: Model comparison chart.
- `reports/figures/task3_tree_overfit.png`: Overfitting chart.
- `docs/task3_summary.md`: Task summary.

### Task 4: Evaluation Metrics and Risk Bands

**Objective:** Evaluate predictive performance using appropriate metrics, examine calibration and lift, and group predictions into risk bands.

**Key files**
- `evaluation.py`: Evaluation helpers.
- `notebooks/03_metrics_and_risk_bands.ipynb`: Evaluation workflow.
- `reports/task4_by_source.csv`: Results by data source.
- `reports/task4_lift_table.csv`: Lift analysis.
- `reports/task4_risk_band_table.csv`: Risk-band summary.
- `reports/task4_scored_with_bands.csv`: Predictions with assigned risk bands.
- `reports/figures/task4_calibration.png`: Calibration results.
- `reports/figures/task4_lift_chart.png`: Lift chart.
- `reports/figures/task4_risk_bands.png`: Risk-band chart.
- `docs/task4_summary.md`: Task summary.
- `docs/manager_note.md`: Manager-facing interpretation and limitations.

### Task 5: Attendance Anomaly Detection

**Objective:** Identify unusual attendance records using an unsupervised anomaly detector and evaluate results against available anomaly labels.

**Key files**
- `anomaly.py`: Anomaly detection implementation.
- `notebooks/04_attendance_anomaly.ipynb`: Detector development and evaluation.
- `03_Data/csv/attendance_monthly_features.csv`: Attendance feature data.
- `03_Data/csv/attendance_anomaly_labels.csv`: Available anomaly labels.
- `03_Data/csv/anomaly_baselines.csv`: Baseline reference data.
- `tests/test_anomaly.py`: Anomaly detector tests.
- `reports/task5_flags_frozen.csv`: Frozen anomaly predictions.
- `reports/task5_metrics.csv`: Evaluation metrics.
- `reports/task5_posthoc_v2.csv`: Post-hoc diagnostic analysis.
- `reports/task5_precision_at_k.csv`: Precision-at-k results.
- `reports/task5_recall_by_type.csv`: Recall by anomaly type.
- `reports/figures/task5_precision_at_k.png`: Precision chart.
- `reports/figures/task5_recall_by_type.png`: Recall chart.
- `docs/task5_summary.md`: Task summary.

## 4. Tech Stack

- **Language:** Python
- **Data processing:** Pandas, NumPy
- **Machine learning:** Scikit-learn
- **Development and analysis:** Jupyter Notebooks
- **Testing:** Pytest
- **Version control:** Git and GitHub

## 5. Run It Locally

### Step 1: Clone the repository

```cmd
git clone https://github.com/jeffyjohnbinu/cortexhr.git
cd cortexhr
```

### Step 2: Navigate to the Phase 1 project directory

```cmd
cd phases/phase1_all_files
```

### Step 3: Create and activate a virtual environment

```cmd
python -m venv .venv
.venv\Scripts\activate
```

### Step 4: Install dependencies

```cmd
pip install -r requirements.txt
```

### Step 5: Run the automated tests

```cmd
python -m pytest -v tests/
```

### Step 6: Run the project checks and notebook workflows

```cmd
python run_all.py
```

The validation summary is written to `reports/phase1_checks.txt`. Additional test output is available in `reports/pytest_output.txt`.

### Step 7: Open a notebook

For example, to open the data audit notebook:

```cmd
jupyter lab notebooks/01_data_audit.ipynb
```

## 6. Architecture

```mermaid
flowchart TD
    A[Workforce CSV Data] --> B[Task 1: Data Audit]
    B --> C[Task 2: Feature Pipeline]
    C --> D[Task 3: Attrition Baselines]
    D --> E[Task 4: Evaluation and Risk Bands]
    F[Attendance Features] --> G[Task 5: Anomaly Detection]
    E --> H[Reports and Evaluation Evidence]
    G --> H
    C --> I[Automated Tests]
    E --> I
    G --> I
    H --> J[Phase 1 Documentation]
```

## 7. How I Verified It Works

The repository includes automated tests, project-check output, notebook workflows, and saved evaluation artifacts.

Evidence files include:

- `reports/pytest_output.txt`: Automated test output.
- `reports/phase1_checks.txt`: Phase 1 validation summary.
- `reports/three_row_test_output.txt`: Three-row test output.
- `reports/task3_benchmark_comparison.csv`: Attrition baseline benchmark comparison.
- `reports/task4_lift_table.csv`: Model lift analysis.
- `reports/task4_risk_band_table.csv`: Risk-band evaluation.
- `reports/task5_metrics.csv`: Attendance anomaly evaluation metrics.

These artifacts support review of the implementation and its evaluation results.

## 8. Limitations and What I Would Do Next

- Review model performance and calibration as additional representative workforce data becomes available.
- Investigate false positives and false negatives to improve the usefulness of attendance anomaly detection.
- Monitor data quality and feature consistency as new data is introduced.
- Extend evaluation and documentation as subsequent phases add requirements.

## 9. Phase 1 Status

Phase 1 covers Tasks 1–5, with source code, notebooks, automated tests, documentation, and evaluation outputs organized under `phases/phase1_all_files/`.

**GitHub repository:** [https://github.com/jeffyjohnbinu/cortexhr](https://github.com/jeffyjohnbinu/cortexhr)

**Phase tag:** `phase-1`

Future phases can be added under the parent `Growman-phases/phases/` directory while keeping the work organized in the same repository.

# CortexHR | Phase 3: Intelligence

**AI/ML Track | Zenith Nova Technologies | Aura Workforce**

Phase 3 implements five intelligence capabilities for the CortexHR workforce platform:

1. Resume ranking against job descriptions.
2. Fairness auditing of the resume screener.
3. Attrition prediction using LightGBM.
4. Explainable employee attrition-risk scoring using SHAP.
5. Fair salary-band recommendations.

This is a clean Phase 3 workspace. Phase 2 anomaly detectors, chatbot and API components are maintained separately in the owner's Phase 2 backup.

---

## Project Status

| Task | Topic | Status |
|---|---|---|
| 11 | Resume ranking | **Completed** |
| 12 | Screener fairness audit | **Completed** |
| 13 | Attrition model v2 | **Completed** |
| 14 | Explainable attrition-risk scoring | **Completed** |
| 15 | Fair pay-band recommendations | **Completed** |

All five tasks have implementation code, evaluation outputs, tests and supporting documentation.

## Architecture

The Phase 3 architecture separates source data, protected validation attributes, task-specific ML pipelines, evaluation and reporting.

```mermaid
flowchart TB
    A["CortexHR Source Workbook<br/>03_Data"]
    B["Exported CSV Datasets<br/>12 datasets"]
    C["Validation Vault<br/>Protected Attributes"]
    D["Starter Helpers<br/>05_Starter"]

    A --> B

    subgraph P["Phase 3 Intelligence Layer"]
        direction TB

        T11["Task 11: Resume Ranking<br/>resume_rank.py"]
        T12["Task 12: Fairness Audit<br/>fairness_audit.py"]
        T13["Task 13: Attrition Model v2<br/>features.py + attrition_model.py"]
        T14["Task 14: SHAP Explanations<br/>attrition_risk.py"]
        T15["Task 15: Fair Pay Bands<br/>pay_model.py"]

        T11 --> T12
        T13 --> T14
    end

    B --> T11
    B --> T12
    B --> T13
    B --> T14
    B --> T15

    C -. "Test-only protected attributes" .-> T12
    C -. "Validation and fairness checks" .-> T14
    C -. "Group fairness evaluation" .-> T15

    D --> T12
    D --> T14
    D --> T15

    subgraph V["Validation and Evaluation"]
        E["Automated Test Suite<br/>195 tests"]
        F["Model Evaluation<br/>ROC-AUC, MAE, R²,<br/>fairness and ranking metrics"]
        G["run_all.py<br/>Notebook execution and checks"]
    end

    T11 --> F
    T12 --> F
    T13 --> F
    T14 --> F
    T15 --> F

    T11 --> E
    T12 --> E
    T13 --> E
    T14 --> E
    T15 --> E

    G --> E
    G --> F

    subgraph O["Deliverables"]
        H["models/<br/>Saved models and model cards"]
        I["reports/<br/>Frozen outputs and evaluation results"]
        J["docs/<br/>Technical reports and limitations"]
    end

    F --> H
    F --> I
    F --> J
```

### Architecture Overview

- **Data layer:** Source workbook and exported datasets provide the inputs for the five tasks.
- **Validation layer:** Protected attributes are kept separately in `04_Validation_Vault/` and used for testing, not as model inputs.
- **Intelligence layer:** Independent modules implement resume ranking, fairness auditing, attrition prediction, SHAP explanations and salary recommendations.
- **Validation layer:** Notebooks, automated tests and model evaluation verify the implementation.
- **Output layer:** Saved models, reports, frozen evidence files and technical documentation preserve the results.

The diagram represents the logical project workflow. It does not imply that every task is deployed as a connected production service.

---

## Task 11: Resume Ranking

**Implementation:** `resume_rank.py`

The resume-ranking pipeline processes resume text before comparing candidates with individual job descriptions.

Workflow:

1. Remove identifying information such as names, email addresses, cities, gender and age words, college tiers, employer names and education lines.
2. Extract skills and years of experience.
3. Calculate must-have skill coverage, nice-to-have coverage, text similarity and experience fit.
4. Rank resumes separately for each job.
5. Generate a short explanation for each ranking.

### Scoring Formula

```text
Score =
    0.45 × Must-have skill coverage
  + 0.15 × Nice-to-have skill coverage
  + 0.25 × TF-IDF text similarity
  + 0.15 × Experience fit
```

Experience fit is capped at the number of years required by the job. The skill dictionary is derived from job descriptions, and similarity is based on job-relevant words.

### Evaluation Results

| Metric | Result |
|---|---:|
| Precision@5 | 0.94 |
| NDCG@5 | 0.98 |
| ROC-AUC | 0.99 |
| Spearman correlation | 0.81 |
| Worst-job Spearman | 0.47 |

Evaluation used 555 resume-job pairs across 10 jobs, with metrics calculated within each job before averaging.

**Data qualification:** The practice data is generated. Performance on real resumes may be lower.

### Privacy and Input Checks

- Protected and identifying information is removed before scoring.
- Swapping names, emails, cities and college tiers produced a 0.0 score change.
- Swapping employer and degree information produced no measured effect from the resumes' skills column.
- All 25 tested twin pairs had a 0.0 score gap.

These checks demonstrate that the score does not read the tested information. They do not, by themselves, establish overall fairness. That is evaluated separately in Task 12.

**Documentation:**
- `docs/task11_summary.md`
- `docs/task11_ranking_api_notes.md`

The API notes describe a possible endpoint; the API itself is not implemented.

---

## Task 12: Screener Fairness Audit

**Implementation:** `fairness_audit.py`

The fairness audit evaluates whether changes to protected or identifying attributes affect resume-ranking scores and ordering.

### Evaluation Results

- Twin resumes received exactly the same score in 250 comparisons across the 25 supplied pairs.
- A further 1,850 counterfactual twin comparisons also produced a zero score gap.
- An intentionally unprotected version of the screener showed a small score gap: mean 0.0003 and maximum 0.008, in both directions.
- Each of the two protections independently removed the measured gap.
- Precision@5 remained 0.94 with and without the protections.

### Ranking Tie Resolution

A separate ranking issue was identified: 48% of scores were tied, and ties were previously ordered by resume ID. This consistently placed a twin below the original in all 250 comparisons.

The `rank_tied` fix resolves this ordering issue.

### Remaining Limitations

- Only names and college tier were tested in the described fairness comparisons.
- Missing skills sections and resume-reading errors can affect extraction.
- The evaluation uses a small generated dataset.
- Passing the tested comparisons does not establish fairness across all real-world candidate populations.

**Source verification:** `unlock_CX-12` was verified as identical in shape, headers and values to `04_Validation_Vault/resume_protected_attrs.csv`. The earlier source-availability caveat is closed.

**Documentation:** `docs/task12_fairness_report.md`

---

## Task 13: Attrition Model v2

**Implementation:** `attrition_model.py`

The attrition model uses the supplied Task 2 feature pipeline in `features.py`, without modifying it.

The evaluation uses:

```python
StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
```

The fold seed is provisional because the completed original Task 3 notebook and configuration were not available for verification.

### Model Comparison

| Evaluation | Result |
|---|---:|
| Reproduced logistic regression ROC-AUC | 0.709 |
| Original reference-sheet logistic ROC-AUC | 0.713 |
| LightGBM ROC-AUC | 0.716 ± 0.027 |
| Mean paired-fold gain | +0.004 |
| 95% interval for gain | -0.020 to +0.028 |

The LightGBM model was tuned within each fold using nested cross-validation.

The pre-stated improvement criterion was a gain of at least +0.010 with the confidence interval entirely above zero.

**Conclusion:** A reliable improvement over logistic regression was not demonstrated.

### Additional Findings

- Monthly attendance and payroll features were excluded because they were available for only 16% of training rows and added no measured value.
- Calibrated probabilities achieved an ECE of 0.013.
- Of the 430 employees scored, 333 also appeared in the training data as 2025-09-30 snapshot rows labelled "stayed".
- The report documents the implications of this overlap.

The saved model is stored in `models/attrition-v2/`, together with `metadata.json` and `MODEL_CARD.md`.

**Documentation:** `docs/task13_attrition_v2_report.md`

---

## Task 14: Explainable Attrition Risk Scoring

**Implementation:** `attrition_risk.py`

The saved `attrition-v2` model scores 430 employees and assigns a risk band.

### Risk Distribution

| Risk band | Employees |
|---|---:|
| High | 43 |
| Medium | 86 |
| Low | 301 |
| **Total** | **430** |

`risk_score_12m` represents the calibrated probability of leaving within 12 months. It is intended for ranking and discussion, not as a guaranteed prediction.

### Explainability

- Exact SHAP values are calculated using `exact_shap` and cross-checked using `shap.TreeExplainer`.
- Contributions are expressed on the scale of the reported score and add up to it.
- Features are grouped into 20 driver groups.
- Seventeen groups may be displayed; three are suppressed.
- The three largest displayed drivers for each employee are converted into plain-English explanations.
- Explanations use phrases such as "Raises risk" and "Lowers risk", with relative magnitude descriptions.

### Responsible Use and Limitations

- Every employee row is marked as requiring human review.
- Experience, absence and leave, and place and education are suppressed from explanations because they may act as proxies for sensitive characteristics.
- These groups remain model inputs and move the score by an average of 0.02 log-odds.
- None of these suppressed groups appeared in a top-three explanation in this dataset.
- Explanation rankings depend on the selected reference employee: the same first reason appeared for 72% of employees, while all three reasons remained the same for 14%.

A human read-aloud review is recorded by the project owner in `reports/task14_human_review_log.csv`. Reviewer name, date and findings were not recorded.

**Documentation:** `docs/task14_risk_report.md`

---

## Task 15: Fair Pay-Band Recommendations

**Implementation:** `pay_model.py`

The salary recommendation model uses linear regression on log offered pay.

### Model Inputs

Only job-related inputs are used:

- Role pay band.
- Pay-inflation index.
- Years of experience.
- Job level.

The model recommends a range:

```text
Low recommendation  = Mid recommendation − 10.0%
High recommendation = Mid recommendation + 10.6%
```

Approximately 80% of historical offers fall within the recommended range, checked out of fold and out of time.

### Evaluation Results

| Metric | Recommended model | Simple role-average baseline |
|---|---:|---:|
| MAE | ₹53,473 | ₹115,413 |
| R² | 0.9824 | 0.9268 |

Against the inflation-corrected baseline, the improvement is smaller, with an MAE improvement of ₹1,697.

Gradient boosting performed worse and could not extrapolate the inflation index effectively. Its out-of-time MAE was ₹89,380 compared with ₹61,445 for the selected model.

### Fairness Evaluation

Historical data showed:

- A career-break pay penalty of approximately 2%.
- A gender pay gap of approximately 1.1% after accounting for the break.
- Career breaks were five times more common among women.

The selected model excludes `career_gap_months` to avoid reproducing this historical penalty.

A model variant using that feature copied approximately 2–3 percentage points of the penalty. The selected model produced group recommendation gaps of 0.02 percentage points.

The model does not repair historical inequality: past offers to women and people with longer career breaks fall below the recommended low range more frequently.

Gender and age are used only for evaluation, never as training features.

**Documentation:** `docs/task15_pay_bands_report.md`

---

## Project Structure

```text
cortexhr/
│
├── 03_Data/
│   ├── 02_CortexHR_AI_ML_Dataset.xlsx
│   ├── DATA_MANIFEST.csv
│   └── csv/
│
├── 04_Validation_Vault/
│   ├── protected_attributes.csv
│   └── resume_protected_attrs.csv
│
├── 05_Starter/
│   ├── cortexhr_helpers.py
│   └── MODEL_CARD_TEMPLATE.md
│
├── notebooks/
│   ├── 11_resume_ranking.ipynb
│   ├── 12_fairness_audit.ipynb
│   ├── 13_attrition_v2.ipynb
│   ├── 14_attrition_risk.ipynb
│   └── 15_pay_bands.ipynb
│
├── docs/
│   ├── task11_summary.md
│   ├── task11_ranking_api_notes.md
│   ├── task12_fairness_report.md
│   ├── task13_attrition_v2_report.md
│   ├── task14_risk_report.md
│   └── task15_pay_bands_report.md
│
├── models/
│   └── attrition-v2/
│       ├── model.joblib
│       ├── metadata.json
│       └── MODEL_CARD.md
│
├── reports/
│   └── Task 11–15 frozen outputs,
│       evaluation results, hashes and evidence
│
├── tests/
│   ├── test_resume_rank.py
│   ├── test_fairness_audit.py
│   ├── test_attrition_model.py
│   ├── test_attrition_risk.py
│   ├── test_pay_model.py
│   └── test_data_files.py
│
├── tools/
│   └── make_data_manifest.py
│
├── resume_rank.py
├── fairness_audit.py
├── features.py
├── attrition_model.py
├── attrition_risk.py
├── pay_model.py
├── run_all.py
├── requirements.txt
└── requirements-models.txt
```

### Data Protection

- Gender, age and college tier attributes are stored in `04_Validation_Vault/`.
- The vault is used for validation and fairness testing, not as a model-training input.
- Automated tests check that gender and age columns do not appear in `03_Data/csv/`.
- Resume text can contain names and college-tier information, so Task 11 removes these before scoring.

The workbook contains the source data and answer-key sheets. Exported CSV datasets are checked against the workbook.

---

## 5. Run It Locally

The following instructions explain how to clone the repository, configure the Python environment, execute the Phase 3 workflows and review the results.

### Step 1: Clone the repository

Open Command Prompt or PowerShell and execute:

```cmd
git clone https://github.com/jeffyjohnbinu/cortexhr.git
cd cortexhr
```

### Step 2: Navigate to the Phase 3 project directory

```cmd
cd phases/phase3_all_files
```

### Step 3: Create and activate a virtual environment

```cmd
python -m venv .venv
.venv\Scripts\activate
```

### Step 4: Install dependencies

Upgrade pip and install the project dependencies:

```cmd
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements-models.txt
```

### Step 5: Run the automated test suite

Execute all Phase 3 tests:

```cmd
python -m pytest -v
```

The tests cover Tasks 11–15, model functionality, fairness checks and data-file validation.

### Step 6: Run all Phase 3 notebooks and project checks

Execute:

```cmd
python run_all.py
```

This script:

- Executes notebooks 11–15.
- Uses a temporary Jupyter kernel connected to the Python environment running the script.
- Runs the automated validation checks.
- Generates the Phase 3 validation summary.

The validation summary is written to:

```text
reports/phase3_checks.txt
```

### Step 7: Open individual notebooks for mentor review

To launch JupyterLab:

```cmd
python -m jupyter lab
```

Open the `notebooks/` directory and select the notebook you want to review.

| Notebook | Task |
|---|---|
| `11_resume_ranking.ipynb` | Resume Ranking |
| `12_fairness_audit.ipynb` | Screener Fairness Audit |
| `13_attrition_v2.ipynb` | Attrition Model v2 |
| `14_attrition_risk.ipynb` | Explainable Attrition-Risk Scoring |
| `15_pay_bands.ipynb` | Fair Salary-Band Recommendations |

### Step 8: Review project outputs and documentation

After execution, review the following directories:

- `reports/` – Evaluation results, validation outputs and supporting evidence.
- `models/` – Saved models, metadata and model cards.
- `docs/` – Technical reports, evaluation findings and limitations.
- `tests/` – Automated test cases for all five tasks.

**Expected verification result:** The final validated test suite contains 195 passing tests.

**Environment note:** Python 3.12 was used for the final verified environment. Python 3.10 compatibility has not been independently verified.

---

## Verification and Test Results

### Final Verification

| Check | Result |
|---|---|
| Final full test suite | **195 passed** |
| Task 11 tests | 36 |
| Task 12 tests | 22 |
| Task 13 tests | 26 |
| Task 14 tests | 57 |
| Task 15 tests | 35 |
| Data-file tests | 19 |
| Exported CSVs compared against workbook | All 14 equal |
| Consecutive sandbox runs | Reports, metadata and saved-model predictions deterministic |

### Earlier Verification

Before Tasks 14 and 15 were added, the test suite reported 103 passing tests. After adding both tasks, the final suite reported 195 passing tests.

The pinned final sandbox environment used:

- Python 3.12
- pandas 2.3.3
- NumPy 2.2.6
- scikit-learn 1.5.2
- LightGBM 4.7.0
- SHAP 0.54.1
- statsmodels 0.14.5

The final 195-test result was also reproduced on the owner's Windows environment.

**Python 3.10 compatibility has not been independently verified in the sandbox.**

---

## Known Gaps and Limitations

1. **Original Task 3 configuration:** The completed Task 3 notebook and original configuration were not available. The supplied `features.py` was used unchanged, but fold seed 42 remains provisional. The reproduced logistic baseline must not be presented as the owner's original Task 3 result.
2. **Attrition model fairness:** A fairness audit of the attrition model itself has not yet been completed.
3. **Generated resume practice data:** Resume-ranking evaluation results may not generalize to real-world resumes.
4. **Resume parsing:** Missing skills sections and unusual wording can cause under-reading.
5. **Attrition training population:** The training data combines historical and snapshot populations, and 333 of the 430 scoring employees also occur in the training data.
6. **SHAP reference sensitivity:** Plain-English explanation ordering can change depending on the selected reference employee.
7. **Salary history:** The recommendation model avoids directly using career-break history, but historical pay inequality remains in the source data.
8. **Python version:** Python 3.10 was not available for sandbox verification.

These limitations are documented to keep model claims transparent and to distinguish completed implementation from further validation work.

---

## Retained Components and Phase Separation

No Phase 2 anomaly-detector, chatbot or API implementation is included in this clean Phase 3 workspace.

The following supporting components were retained where needed:

- `features.py` from the earlier attrition feature-engineering work, unchanged.
- `05_Starter/cortexhr_helpers.py`.
- `MODEL_CARD_TEMPLATE.md`.
- Attendance and payroll monthly feature inputs.
- Frozen-output and test documentation conventions.

The original Phase 2 implementation remains in the owner's separate backup.

---

## Conclusion

Phase 3 completes five AI/ML tasks covering resume ranking, screener fairness, attrition prediction, explainability and salary recommendations.

The project includes task-specific implementations, evaluation notebooks, saved models, documentation, frozen reports and automated tests. The final verification suite reports **195 passing tests**.

The results also identify areas requiring continued validation, including the provisional Task 3 fold configuration, attrition-model fairness and the limitations of generated and historical datasets.

The models are intended to support human review and informed decision-making, not to replace human judgment in hiring, employee-risk assessment or compensation decisions.

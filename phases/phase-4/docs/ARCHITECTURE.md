# CortexHR architecture (Task 20)

Picture: `docs/architecture.png` (`python tools/make_architecture.py` redraws it). "6 model categories" means six kinds of model holding **seven released model versions**: (1) anomaly detectors, two versions (`iforest-rules-attendance-1.0`, `iforest-rules-payroll-1.0`), (2) chatbot intent `tfidf-lr-intent-1.0`, (3) resume ranker `resume-rank-v1`, (4) attrition `attrition-v2`, (5) pay bands `payband-v1`, (6) headcount forecast `headcount-flow-v1`. Text version for GitHub (Mermaid renders it):

```mermaid
flowchart LR
  D[03_Data/csv<br/>synthetic HR data] -->|train| M[6 model categories<br/>7 released versions<br/>models/]
  V[(04_Validation_Vault<br/>labels, gender, age<br/>TEST ONLY)] -.->|measure, never input| M
  M --> R[release_manifest.json<br/>sha256 + library pins]
  R -->|verified at start-up| API[One FastAPI service /v1<br/>Render, Docker]
  H[mock HR service<br/>inside the container] --- API
  API --> C[Insights Console<br/>Streamlit, Render]
  C --> U[HR, payroll, recruiter,<br/>employee, finance]
  MON[monitor.py<br/>GitHub Actions weekly] -->|latest_status.json| API
```

Follow one employee through it: `attrition_scoring_2026` row for EMP-0403, then `features.py` pipeline, then `attrition-v2` (calibrated probability 0.415), then `risk_bands` (High, top 10% of the 430), then exact SHAP values joined into driver groups, three plain sentences, then `GET /v1/attrition/risk/EMP-0403` (needs the API key), then the Risk tab of the console with the label "AI-generated, for human review", then an HR person starts a conversation. Monitoring watches the inputs of that chain every Monday.

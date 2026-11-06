# CortexHR | AI/ML Workforce Analytics & HR Assistant

CortexHR is an AI-powered workforce analytics and HR decision-support project developed for **Zenith Nova Technologies, part of Aura Workforce**. It brings together workforce analytics, anomaly detection, explainable machine-learning workflows, REST APIs, and conversational HR assistance to help HR teams and workforce administrators identify workforce patterns, investigate unusual records, and access HR information more efficiently.

## Project Development

CortexHR was developed across three phases:

- **Phase 1: Workforce Analytics (Tasks 1–4)**  
  Focused on workforce data auditing, preprocessing, feature engineering, baseline model development, attrition prediction, and employee risk-band analysis. This phase is preserved in Git history under the `phase-1` tag.

- **Phase 2: Core Development (Tasks 5–10)**  
  Extended the project with attendance and payroll anomaly detection, explainable anomaly results, a FastAPI service, HR intent classification, and a conversational HR assistant with session memory, slot filling, and role-based permissions.

- **Phase 3: Intelligence (Tasks 11–15)**  
  Added AI/ML intelligence capabilities, including resume ranking against job descriptions, fairness auditing of the resume screener, attrition prediction using LightGBM, explainable attrition-risk scoring with SHAP, and fair salary-band recommendations. This phase includes evaluation notebooks, automated tests, reports, model documentation, and supporting evidence.

**Current repository status:** The repository contains the three phases of CortexHR development. Phase 1 is retained as historical project work, Phase 2 contains the core workforce analytics and HR assistant implementation, and Phase 3 is maintained as a separate AI/ML implementation under `phases/phase3_all_files`.

## Live Demo

No public live demo is currently deployed. Phase 2 can be run locally, with interactive API documentation available at `http://localhost:8000/docs`. Phase 3 provides a separate local validation workflow through its `run_all.py` script.
